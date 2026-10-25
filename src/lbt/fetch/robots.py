"""robots.txt parsing and enforcement.

Implements the parts of the de-facto standard (RFC 9309) that matter for a polite
crawler:

* group selection by ``User-agent`` (longest matching token, ``*`` as fallback);
* ``Allow`` / ``Disallow`` with ``*`` wildcards and ``$`` end anchors, where the
  most specific (longest) rule wins and ``Allow`` wins ties;
* ``Crawl-delay`` per group, exposed so the fetcher can throttle itself.

Parsed policies are cached per origin to avoid re-downloading robots.txt for
every URL.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from lbt.errors import FetchError, RobotsDisallowedError
from lbt.fetch.base import TextFetcher
from lbt.logging import get_logger
from lbt.urls import normalize_url, origin_of

logger = get_logger(__name__)

_ROBOTS_PATH = "/robots.txt"


@dataclass(frozen=True, slots=True)
class RobotsRule:
    """A single Allow/Disallow directive."""

    pattern: str
    allow: bool
    regex: re.Pattern[str] = field(compare=False, repr=False)
    specificity: int = field(compare=False, default=0)

    def matches(self, path: str) -> bool:
        return self.regex.match(path) is not None


def _compile_pattern(pattern: str) -> tuple[re.Pattern[str], int]:
    end_anchored = pattern.endswith("$")
    body = pattern[:-1] if end_anchored else pattern
    regex = "^" + "".join(".*" if char == "*" else re.escape(char) for char in body)
    if end_anchored:
        regex += "$"
    return re.compile(regex), len(body)


def _make_rule(pattern: str, *, allow: bool) -> RobotsRule | None:
    pattern = pattern.strip()
    if not pattern:
        return None  # "Disallow:" with no value means "allow everything"
    regex, specificity = _compile_pattern(pattern)
    return RobotsRule(pattern=pattern, allow=allow, regex=regex, specificity=specificity)


@dataclass(frozen=True, slots=True)
class RobotsPolicy:
    """Rules that apply to one user agent on one origin."""

    rules: tuple[RobotsRule, ...] = ()
    crawl_delay: float | None = None

    def is_allowed(self, url_or_path: str) -> bool:
        """Whether the given URL/path may be fetched by this agent."""
        parts = urlsplit(url_or_path)
        path = parts.path or "/"
        if parts.query:
            path = f"{path}?{parts.query}"

        best: RobotsRule | None = None
        for rule in self.rules:
            if not rule.matches(path):
                continue
            if (
                best is None
                or rule.specificity > best.specificity
                or (rule.specificity == best.specificity and rule.allow)
            ):
                best = rule
        return True if best is None else best.allow


@dataclass(slots=True)
class _Group:
    agents: list[str] = field(default_factory=list)
    rules: list[RobotsRule] = field(default_factory=list)
    crawl_delay: float | None = None


def _parse_groups(text: str) -> list[_Group]:
    groups: list[_Group] = []
    current: _Group | None = None
    in_directives = False

    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, _, value = line.partition(":")
        key = key.strip().lower()
        value = value.strip()

        if key in {"user-agent", "useragent"}:
            if current is None or in_directives:
                current = _Group()
                groups.append(current)
                in_directives = False
            current.agents.append(value.lower())
            continue

        if current is None:
            continue  # directives before any User-agent are ignored

        in_directives = True
        if key in {"allow", "disallow"}:
            rule = _make_rule(value, allow=key == "allow")
            if rule is not None:
                current.rules.append(rule)
        elif key == "crawl-delay":
            try:
                delay = float(value)
            except ValueError:
                logger.warning("robots.invalid_crawl_delay", value=value)
                continue
            if delay >= 0:
                current.crawl_delay = max(current.crawl_delay or 0.0, delay)

    return groups


def _product_token(user_agent: str) -> str:
    return user_agent.split("/", 1)[0].split(" ", 1)[0].strip().lower()


def parse_robots(text: str, user_agent: str) -> RobotsPolicy:
    """Parse ``text`` and return the policy that applies to ``user_agent``."""
    groups = _parse_groups(text)
    ua = user_agent.lower()
    token = _product_token(user_agent)

    def specificity(agent: str) -> int:
        if agent == "*":
            return 0
        if agent and (token.startswith(agent) or ua.startswith(agent)):
            return len(agent)
        return -1

    scored = [(specificity(agent), group) for group in groups for agent in group.agents]
    best = max((score for score, _ in scored), default=-1)
    if best < 0:
        return RobotsPolicy()

    selected = [group for score, group in scored if score == best]
    rules: list[RobotsRule] = []
    delays: list[float] = []
    for group in selected:
        rules.extend(group.rules)
        if group.crawl_delay is not None:
            delays.append(group.crawl_delay)

    return RobotsPolicy(tuple(rules), crawl_delay=max(delays) if delays else None)


@dataclass(slots=True)
class _CacheEntry:
    policy: RobotsPolicy
    expires_at: float


class RobotsChecker:
    """Fetches, caches and enforces robots.txt policies per origin."""

    def __init__(
        self,
        fetcher: TextFetcher,
        *,
        user_agent: str,
        ttl_seconds: int = 3600,
        enabled: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._fetcher = fetcher
        self._user_agent = user_agent
        self._ttl = ttl_seconds
        self._enabled = enabled
        self._clock = clock
        self._cache: dict[str, _CacheEntry] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    @property
    def enabled(self) -> bool:
        return self._enabled

    def clear(self) -> None:
        """Forget all cached policies."""
        self._cache.clear()

    async def policy_for(self, url: str) -> RobotsPolicy:
        """Return the robots policy for the origin of ``url``."""
        origin = origin_of(url)
        entry = self._cache.get(origin)
        now = self._clock()
        if entry is not None and entry.expires_at > now:
            return entry.policy

        lock = self._locks.setdefault(origin, asyncio.Lock())
        async with lock:
            entry = self._cache.get(origin)
            now = self._clock()
            if entry is not None and entry.expires_at > now:
                return entry.policy
            policy = await self._load(origin)
            self._cache[origin] = _CacheEntry(policy, now + self._ttl)
            return policy

    async def _load(self, origin: str) -> RobotsPolicy:
        try:
            text = await self._fetcher.fetch_text(f"{origin}{_ROBOTS_PATH}")
        except FetchError as exc:
            # An unreachable robots.txt is treated as "no restrictions" but logged.
            logger.warning("robots.unavailable", origin=origin, error=str(exc))
            return RobotsPolicy()
        if text is None:
            logger.debug("robots.missing", origin=origin)
            return RobotsPolicy()
        policy = parse_robots(text, self._user_agent)
        logger.debug(
            "robots.loaded",
            origin=origin,
            rules=len(policy.rules),
            crawl_delay=policy.crawl_delay,
        )
        return policy

    async def check(self, url: str) -> RobotsPolicy:
        """Raise :class:`RobotsDisallowedError` when ``url`` must not be fetched."""
        url = normalize_url(url)
        if not self._enabled:
            return RobotsPolicy()
        policy = await self.policy_for(url)
        if not policy.is_allowed(url):
            logger.info("robots.disallowed", url=url)
            raise RobotsDisallowedError("Blocked by robots.txt", url=url, status_code=403)
        return policy
