import json
import sys
import os
from pathlib import Path
import logging

from .utils_logging import setup_logging
from .extractor import InMemoryExtractor
from .validator import validate_extraction_dict
from .analyzer import analyze_to_files
from .config import INPUT_PATH, OUTPUT_DIR, SUMMARY_LOG, LOG_FILE, VIDEO_EXTS

def iter_videos(path: Path):
    """Рекурсивно ищет видеофайлы по расширениям в указанном пути (файл или директория) и 
    возвращает отсортированный список путей.

    Args:
       - path - Path - путь к файлу или директории, где искать видео

    Returns:
       - videos - List[Path] - отсортированный список путей к найденным видеофайлам 
    """
    if path.is_file():
        return [path]
    vids = []
    for root, _, files in os.walk(path):
        for fn in files:
            if Path(fn).suffix.lower() in VIDEO_EXTS:
                vids.append(Path(root) / fn)
    vids.sort()
    return vids

def append_summary(row):
    """
    Добавляет одну строку-результат в суммарный JSONL-лог пайплайна (файл SUMMARY_LOG).

    Args:
       - row - Dict[str, object] - словарь с результатами обработки одного видео (статус, метрики, пути артефактов и т.п.)

    Returns:
       - None - None - побочный эффект: дописывает строку JSON в файл SUMMARY_LOG

    Exception:
      - OSError - при проблемах с доступом к файлу/директории логов
      - TypeError - если в row есть не сериализуемые в JSON объекты
    """
    SUMMARY_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(SUMMARY_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False))
        f.write("\n")

def get_features():
    """
    Выполняет пакетную обработку: настраивает логирование, находит видео, для каждого видео запускает извлечение данных,
    валидацию и анализ; сохраняет артефакты и пишет суммарный лог.

    Args:
       - (без аргументов)

    Returns:
       - None - None - побочные эффекты: создаёт подпапки в OUTPUT_DIR, записывает файлы отчётов и JSONL-лог

    Exception:
      - SystemExit - когда не найдено ни одного видео в INPUT_PATH
    """
    setup_logging(LOG_FILE, "INFO")
    blog = logging.getLogger("ps.batch")
    blog.info("batch start: input=%s, output=%s", str(INPUT_PATH), str(OUTPUT_DIR))

    vids = iter_videos(INPUT_PATH)
    if not vids:
        print(f"[ERROR] No videos found at {INPUT_PATH}")
        blog.error("no videos found at %s", str(INPUT_PATH))
        sys.exit(1)

    SUMMARY_LOG.parent.mkdir(parents=True, exist_ok=True)
    if SUMMARY_LOG.exists():
        SUMMARY_LOG.unlink()

    extractor = InMemoryExtractor()

    for vpath in vids:
        print(f"\n=== Processing: {vpath} ===")
        row = {"video": str(vpath), "status": "started"}
        try:
            blog.info("process: %s", str(vpath))
            data = extractor.run(str(vpath))
            ok, vreport = validate_extraction_dict(data)
            row["validation"] = vreport
            if not ok:
                blog.warning("validation failed: %s", "; ".join(vreport.get("reasons", [])))
                row["status"] = "validation_failed"
                append_summary(row)
                print("[FAIL] Validation failed:", "; ".join(vreport.get("reasons", [])))
                continue
            else:
                blog.info("validation passed")

            out_dir = OUTPUT_DIR / Path(vpath).stem
            result = analyze_to_files(data, out_dir)
            row["status"] = "ok"
            row["outputs"] = result["outputs"]
            row["metrics"] = result["metrics"]["global_metrics"]
            append_summary(row)
            blog.info("done: %s", str(vpath))
            print("[OK] Saved outputs to:", out_dir)

        except Exception as e:
            logging.getLogger("ps.batch").exception("error on %s", str(vpath))
            row["status"] = "error"
            row["error"] = str(e)
            append_summary(row)
            print("[ERROR]", e)

    print("\nBatch finished. Summary log:", SUMMARY_LOG)
    blog.info("batch finished. summary → %s", str(SUMMARY_LOG))