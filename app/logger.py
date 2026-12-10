
import logging
from logging.handlers import RotatingFileHandler

from app.config import CONFIG, get_path


def setup_logger():

    log_path = get_path("log_file")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    log_level = getattr(
        logging,
        CONFIG["logging_level"].upper()
    )

    file_handler = RotatingFileHandler(
        log_path,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8"
    )

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    file_handler.setFormatter(formatter)

    logger = logging.getLogger("vj_assist_ai")
    logger.setLevel(log_level)

    if not logger.handlers:
        logger.addHandler(file_handler)

    return logger


logger = setup_logger()
