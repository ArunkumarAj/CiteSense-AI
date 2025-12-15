import logging
import os

def get_logger():
    logger = logging.getLogger("rag-assistant")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    os.makedirs("rag-assistant/logs", exist_ok=True)
    fh = logging.FileHandler("rag-assistant/logs/app.log")
    ch = logging.StreamHandler()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh.setFormatter(fmt)
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger

