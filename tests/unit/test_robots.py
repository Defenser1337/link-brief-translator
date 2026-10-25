"""robots.txt parsing and enforcement matrix."""

from __future__ import annotations

import pytest

from lbt.errors import FetchError, RobotsDisallowedError
from lbt.fetch.base import TextFetcher
from lbt.fetch.robots import RobotsChecker, parse_robots

UA = "lbt/0.1 (+https://github.com/defenser/link-brief-translator)"


@pytest.mark.parametrize(
    ("path", "allowed"),
    [
        ("/public/page", True),
        ("/private/page", False),
        ("/private", False),
        # Disallow is a prefix match, so /private also covers /privately-named.
        ("/privately-named", False),
        ("/", True),
    ],
)
def test_basic_allow_disallow(path: str, allowed: bool) -> None:
    policy = parse_robots("User-agent: *\nDisallow: /private\n", UA)
    assert policy.is_allowed(path) is allowed


def test_longest_rule_wins() -> None:
    text = "User-agent: *\nDisallow: /private\nAllow: /private/public\n"
    policy = parse_robots(text, UA)
    assert policy.is_allowed("/private/x") is False
    assert policy.is_allowed("/private/public/x") is True


def test_allow_wins_on_tie() -> None:
    text = "User-agent: *\nDisallow: /same\nAllow: /same\n"
    assert parse_robots(text, UA).is_allowed("/same") is True


def test_wildcards_and_end_anchor() -> None:
    text = "User-agent: *\nDisallow: /*.pdf$\nDisallow: /search?*\n"
    policy = parse_robots(text, UA)
    assert policy.is_allowed("/docs/report.pdf") is False
    assert policy.is_allowed("/docs/report.pdf.html") is True
    assert policy.is_allowed("/search?q=ir") is False
    assert policy.is_allowed("/about") is True


def test_query_string_is_part_of_the_path() -> None:
    policy = parse_robots("User-agent: *\nDisallow: /page?print=1\n", UA)
    assert policy.is_allowed("https://example.com/page?print=1") is False
    assert policy.is_allowed("https://example.com/page") is True


def test_specific_agent_group_overrides_star() -> None:
    text = "User-agent: *\nDisallow: /\n\nUser-agent: lbt\nAllow: /\nDisallow: /cgi-bin\n"
    policy = parse_robots(text, UA)
    assert policy.is_allowed("/article") is True
    assert policy.is_allowed("/cgi-bin/x") is False


def test_other_agent_group_is_ignored() -> None:
    text = "User-agent: Googlebot\nDisallow: /\n"
    assert parse_robots(text, UA).is_allowed("/anything") is True


def test_groups_with_same_agent_are_merged() -> None:
    text = "User-agent: lbt\nDisallow: /a\n\nUser-agent: lbt\nDisallow: /b\nCrawl-delay: 2\n"
    policy = parse_robots(text, UA)
    assert policy.is_allowed("/a") is False
    assert policy.is_allowed("/b") is False
    assert policy.crawl_delay == 2.0


def test_tie_between_agent_groups_takes_max_crawl_delay() -> None:
    text = "User-agent: lbt\nCrawl-delay: 1\n\nUser-agent: lbt\nCrawl-delay: 3\n"
    assert parse_robots(text, UA).crawl_delay == 3.0


def test_empty_disallow_allows_everything() -> None:
    policy = parse_robots("User-agent: *\nDisallow:\n", UA)
    assert policy.is_allowed("/whatever") is True


def test_comments_and_malformed_lines_are_ignored() -> None:
    text = (
        "# global\n"
        "User-agent: *  # everyone\n"
        "\n"
        "garbage line without colon\n"
        "Crawl-delay: soon\n"
        "Disallow: /secret  # no\n"
    )
    policy = parse_robots(text, UA)
    assert policy.is_allowed("/secret") is False
    assert policy.crawl_delay is None


def test_directives_before_user_agent_are_ignored() -> None:
    assert parse_robots("Disallow: /\n", UA).is_allowed("/x") is True


class StubTextFetcher(TextFetcher):
    """In-memory ``TextFetcher`` standing in for the HTTP fetcher."""

    def __init__(self, responses: dict[str, str | None]) -> None:
        self.responses = responses
        self.calls: list[str] = []

    async def fetch_text(self, url: str) -> str | None:
        self.calls.append(url)
        return self.responses.get(url)


async def test_checker_blocks_disallowed_url() -> None:
    fetcher = StubTextFetcher({"https://ex.com/robots.txt": "User-agent: *\nDisallow: /no\n"})
    checker = RobotsChecker(fetcher, user_agent=UA)

    with pytest.raises(RobotsDisallowedError):
        await checker.check("https://ex.com/no/page")

    assert fetcher.calls == ["https://ex.com/robots.txt"]


async def test_checker_caches_policy_per_origin() -> None:
    fetcher = StubTextFetcher({"https://ex.com/robots.txt": "User-agent: *\nDisallow: /no\n"})
    checker = RobotsChecker(fetcher, user_agent=UA)

    await checker.check("https://ex.com/a")
    await checker.check("https://ex.com/b")
    await checker.check("https://other.com/a")

    assert fetcher.calls.count("https://ex.com/robots.txt") == 1
    assert fetcher.calls.count("https://other.com/robots.txt") == 1


async def test_checker_honours_ttl() -> None:
    now = [0.0]
    fetcher = StubTextFetcher({"https://ex.com/robots.txt": "User-agent: *\nAllow: /\n"})
    checker = RobotsChecker(fetcher, user_agent=UA, ttl_seconds=10, clock=lambda: now[0])

    await checker.check("https://ex.com/a")
    now[0] = 5.0
    await checker.check("https://ex.com/a")
    assert len(fetcher.calls) == 1

    now[0] = 11.0
    await checker.check("https://ex.com/a")
    assert len(fetcher.calls) == 2


async def test_missing_robots_txt_allows_everything() -> None:
    fetcher = StubTextFetcher({})
    checker = RobotsChecker(fetcher, user_agent=UA)
    await checker.check("https://ex.com/whatever")


async def test_unreachable_robots_txt_allows_and_is_not_fatal() -> None:
    class BrokenFetcher(StubTextFetcher):
        async def fetch_text(self, url: str) -> str | None:
            raise FetchError("connection refused", url=url)

    checker = RobotsChecker(BrokenFetcher({}), user_agent=UA)
    await checker.check("https://ex.com/a")


async def test_clear_forces_refetch() -> None:
    fetcher = StubTextFetcher({"https://ex.com/robots.txt": "User-agent: *\nAllow: /\n"})
    checker = RobotsChecker(fetcher, user_agent=UA)
    await checker.check("https://ex.com/a")
    await checker.check("https://ex.com/a")
    checker.clear()
    await checker.check("https://ex.com/a")
    assert len(fetcher.calls) == 2


async def test_disabled_checker_does_not_fetch() -> None:
    fetcher = StubTextFetcher({})
    checker = RobotsChecker(fetcher, user_agent=UA, enabled=False)
    await checker.check("https://ex.com/whatever")
    assert fetcher.calls == []
    assert checker.enabled is False
