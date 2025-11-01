import sys
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

def setup_logging(log_path: Path, level_name: str = "INFO") -> logging.Logger:
    """Создаёт и настраивает логгер 'ps' с ротацией файла логов и выводом в stdout: 
    очищает старые хендлеры, добавляет RotatingFileHandler и StreamHandler с единым форматом сообщений.
        Args:
        - log_path - Path - путь к файлу лога; родительская папка будет создана при необходимости
        - level_name - str - уровень логирования ('CRITICAL' | 'ERROR' | 'WARNING' | 'INFO' | 'DEBUG')

        Returns:
            - logger - logging.Logger - настроенный логгер 'ps' с ротацией файла (maxBytes≈2MB, backupCount=3) и потоковым выводом в stdout

        Exception:
            - OSError - когда не удаётся создать каталог логов или открыть файл лога
            - PermissionError - когда нет прав на запись в каталог/файл логов
            - TypeError - когда level_name не является строкой (нельзя вызвать .upper())
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    level = getattr(logging, level_name.upper(), logging.INFO)
    logger = logging.getLogger("ps")
    logger.setLevel(level)
    logger.handlers.clear()

    fh = RotatingFileHandler(log_path, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger

def clamp(val, a: int | float, b: int | float) -> int | float:
    """Ограничивает значение нижней и верхней границей (включительно): 
    возвращает val, если a ≤ val ≤ b; иначе a, если val < a; иначе b, если val > b.
        
        Args:
            - val - int | float - исходное значение
            - a - int | float - нижняя граница (включительно)
            - b - int | float - верхняя граница (включительно)

        Returns:
            - clamped - int | float - значение, ограниченное интервалом [a, b]

        Exception:
            - TypeError - когда аргументы несравнимы (max/min не могут упорядочить значения)
        """
    return max(a, min(b, val))