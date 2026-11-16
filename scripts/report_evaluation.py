"""Render the Gazeta evaluation JSON as a Markdown report.

Usage:
    uv run python scripts/report_evaluation.py \
        --input evaluation/gazeta-50.json --output docs/evaluation-report.md
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any

STRATEGIES = ("single-shot", "map-reduce", "refine")


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for strategy in STRATEGIES:
        selected = [row for row in rows if row["strategy"] == strategy]
        valid = [row for row in selected if "rougeL" in row]
        result[strategy] = {
            "success": len(valid),
            "failed": len(selected) - len(valid),
            "rougeL": mean(row["rougeL"] for row in valid) if valid else None,
            "cosine": mean(row["cosine"] for row in valid) if valid else None,
            "seconds": sum(row["seconds"] for row in selected),
            "mean_seconds": mean(row["seconds"] for row in selected) if selected else 0.0,
        }
    return result


def _article_table(rows: list[dict[str, Any]]) -> str:
    by_article: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        by_article[row["index"]][row["strategy"]] = row

    lines = [
        "| index | single-shot ROUGE-L | single-shot cosine | "
        "map-reduce ROUGE-L | map-reduce cosine | refine ROUGE-L | refine cosine |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index in sorted(by_article):
        cells = [str(index)]
        for strategy in STRATEGIES:
            row = by_article[index].get(strategy, {})
            cells.extend([_fmt(row.get("rougeL")), _fmt(row.get("cosine"))])
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render(report: dict[str, Any], source: str) -> str:
    metadata = report["metadata"]
    rows = report["results"]
    aggregate = report.get("aggregate") or _aggregate(rows)
    completed_articles = len({row["index"] for row in rows})
    truncated = sorted({row["index"] for row in rows if row.get("truncated")})
    complete = len(rows) == len(metadata["indices"]) * len(STRATEGIES)
    status = "завершена" if complete else "ЧАСТИЧНАЯ"
    environment = [
        metadata.get("runtime"),
        metadata.get("cpu"),
        metadata.get("ram"),
        metadata.get("workers"),
    ]
    environment_text = "; ".join(str(item) for item in environment if item)
    lines = [
        "# Оценка суммаризации на 50 статьях IlyaGusev/gazeta",
        "",
        f"Источник данных: `{source}`. Статус: **{status}** "
        f"({completed_articles} статей, {len(rows)} строк из "
        f"{len(metadata['indices']) * len(STRATEGIES)}).",
        "",
        "## Протокол",
        "",
        "- Набор: `IlyaGusev/gazeta`, split `test`, revision "
        f"`{metadata['revision']}`, seed `{metadata['seed']}`.",
        f"- Выборка: {len(metadata['indices'])} статей, зафиксированные индексы "
        f"`{metadata['indices']}`.",
        "- Для всех стратегий использовался один и тот же текст: первый чанк "
        "после разбиения с лимитом 6000 оценочных токенов; если статья длиннее, "
        "она помечена как `truncated`.",
        f"- Язык резюме: `ru`, длина: `{metadata.get('length', 'medium')}`, "
        f"`max_bullets={metadata.get('max_bullets', 7)}`. Стратегии вызывались "
        "напрямую через `SummarizeOptions(language='ru')`; пост-обрезка длины "
        "пайплайна в этом прогоне не применялась.",
        "- Map-reduce и refine дополнительно режут текст на чанки по 800 "
        "оценочных токенов; single-shot получает весь первый чанк до 6000 токенов.",
        f"- Chat-модель: `{metadata['chat_model']}`; embeddings: "
        f"`{metadata['embedding_model']}` (OpenAI-compatible `/v1/embeddings`).",
        f"- Python при запуске: `{metadata.get('python', '?')}`; выборка "
        f"`{metadata.get('selection', '')}`.",
        f"- Усечено статей: {len(truncated)} из {len(metadata['indices'])}"
        + (f" (индексы: `{truncated}`)." if truncated else "."),
        *([f"- Окружение: {environment_text}."] if environment_text else []),
        "",
        "## Метрики",
        "",
        "- **ROUGE-L F1** — пересечение LCS с эталонной аннотацией, "
        "Unicode-токенизация (`rouge-score`).",
        "- **Cosine similarity** — косинус между эмбеддингами эталона и "
        "сгенерированного резюме; на вход embeddings поданы первые 400 "
        "Unicode-символов, чтобы уложиться в окно модели.",
        "- **Время** — фактическое время строки, включая вызов модели и "
        "embeddings; строки выполнялись параллельно, поэтому сумма не равна "
        "времени настенных часов.",
        "",
        "## Агрегированные результаты",
        "",
        "| Стратегия | Успешно | Ошибок | ROUGE-L F1 | Cosine | Сумма времени, с | Среднее, с |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for strategy in STRATEGIES:
        item = aggregate[strategy]
        lines.append(
            f"| {strategy} | {item['success']} | {item['failed']} | "
            f"{_fmt(item['rougeL'])} | {_fmt(item['cosine'])} | "
            f"{_fmt(item['seconds'], 1)} | {_fmt(item.get('mean_seconds'), 1)} |"
        )

    valid_rows = [row for row in rows if "rougeL" in row]
    if valid_rows:
        best_rouge = max(valid_rows, key=lambda row: row["rougeL"])
        best_cosine = max(valid_rows, key=lambda row: row["cosine"])
        lines.extend(
            [
                "",
                "## Наблюдения",
                "",
                f"- Лучший ROUGE-L: `{best_rouge['strategy']}` на статье "
                f"`{best_rouge['index']}` — {_fmt(best_rouge['rougeL'])}.",
                f"- Лучший cosine: `{best_cosine['strategy']}` на статье "
                f"`{best_cosine['index']}` — {_fmt(best_cosine['cosine'])}.",
                "- Сравнение стратегий имеет смысл только при одинаковом числе "
                "успешных строк; смотрите колонку «Ошибок».",
                "- Качество ограничено компактной моделью Qwen2.5-1.5B Q4 и "
                "эвристическим усечением длинных статей.",
                "",
                "### Разброс ROUGE-L и cosine",
                "",
                "| Стратегия | ROUGE-L mean | median | min | max | "
                "Cosine mean | median | min | max |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for strategy in STRATEGIES:
            selected = [row for row in valid_rows if row["strategy"] == strategy]
            rouge = [row["rougeL"] for row in selected]
            cosine = [row["cosine"] for row in selected]
            lines.append(
                f"| {strategy} | {_fmt(mean(rouge))} | {_fmt(median(rouge))} | "
                f"{_fmt(min(rouge))} | {_fmt(max(rouge))} | "
                f"{_fmt(mean(cosine))} | {_fmt(median(cosine))} | "
                f"{_fmt(min(cosine))} | {_fmt(max(cosine))} |"
            )
        wins = dict.fromkeys(STRATEGIES, 0)
        ties = 0
        for index in {row["index"] for row in valid_rows}:
            by_strategy = {
                row["strategy"]: row["rougeL"] for row in valid_rows if row["index"] == index
            }
            if len(by_strategy) < len(STRATEGIES):
                continue
            top = max(by_strategy.values())
            winners = [strategy for strategy, value in by_strategy.items() if value == top]
            if len(winners) > 1:
                ties += 1
            else:
                wins[winners[0]] += 1
        lines.append("")
        lines.append(
            "- Побед по ROUGE-L: "
            + ", ".join(f"`{strategy}` — {count}" for strategy, count in wins.items())
            + (f"; ничьих — {ties}." if ties else ".")
        )
        best_mean = max(
            STRATEGIES,
            key=lambda strategy: (
                aggregate[strategy]["rougeL"] if aggregate[strategy]["rougeL"] is not None else -1.0
            ),
        )
        fastest = min(
            STRATEGIES,
            key=lambda strategy: aggregate[strategy].get("mean_seconds") or float("inf"),
        )
        lines.append(
            f"- Лучший средний ROUGE-L: `{best_mean}`; самая быстрая стратегия: "
            f"`{fastest}` ({_fmt(aggregate[fastest].get('mean_seconds'), 1)} с в среднем)."
        )

    errors = [row for row in rows if "error" in row]
    if errors:
        lines.extend(["", "## Ошибки", "", "| index | strategy | error |", "|---:|---|---|"])
        for row in errors:
            lines.append(f"| {row['index']} | {row['strategy']} | {row['error']} |")

    lines.extend(
        [
            "",
            "## Ограничения",
            "",
            "- Один прогон без повторов; генерация модели не гарантирует "
            "детерминизм, поэтому небольшие колебания метрик возможны.",
            "- Статьи длиннее 6000 оценочных токенов усекаются до первого чанка; "
            "в этом прогоне таких статей не было (флаг `truncated=0`).",
            "- Эмбеддинги считаются по первым 400 символам, а ROUGE-L — по "
            "полному тексту резюме; метрики измеряют разные аспекты качества.",
            "- Оценка вызывает стратегии напрямую, без пользовательской "
            "пост-обрезки `short/medium/long`; результаты показывают качество "
            "самих стратегий, а не итогового пайплайна с ограничением длины.",
            "- Прогон выполнен на CPU (Intel i5-1135G7, 8 потоков, ~15 ГБ RAM) "
            "с llama.cpp; на другом железе время будет другим.",
            f"- JSON с постатейными результатами и исходными текстами резюме: `{source}`.",
            "",
            "## Результаты по статьям",
            "",
            _article_table(rows),
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("evaluation/gazeta-50.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/evaluation-report.md"))
    args = parser.parse_args()
    report = json.loads(args.input.read_text(encoding="utf-8"))
    document = render(report, str(args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(document, encoding="utf-8")


if __name__ == "__main__":
    main()
