
from app.logger import logger
from app.config import get_path

logger.info("VJ Assist AI application started")
logger.warning("This is a test warning")
logger.error("This is a test error")

print("Logging test completed successfully!")
print("Log file:", get_path("log_file"))
