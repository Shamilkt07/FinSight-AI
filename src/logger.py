import logging
import os


def setup_logging():
    """
    Sets up the logging configuration.
    This function creates the logs folder and configures the log format.
    """
    LOG_DIR = "logs"
    os.makedirs(LOG_DIR, exist_ok=True)

    # Configure logging to file
    logging.basicConfig(
        filename=f"{LOG_DIR}/app.log",
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        filemode="a",  # Append mode
    )

    # ALSO add a "StreamHandler" so logs show up in your Terminal (VS Code)
    # This solves the "where is my output?" problem!
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    console.setFormatter(formatter)
    logging.getLogger("").addHandler(console)


# Create a default logger (optional, but good compatibility)
logger = logging.getLogger("FinSightAI")
