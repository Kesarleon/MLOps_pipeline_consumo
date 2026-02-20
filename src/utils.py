import yaml
import logging
import os

def load_config(config_path='config.yaml'):
    """Loads the configuration file."""
    try:
        if config_path.startswith("gs://"):
            import gcsfs
            fs = gcsfs.GCSFileSystem()
            with fs.open(config_path, 'r') as file:
                config = yaml.safe_load(file)
        else:
            with open(config_path, 'r') as file:
                config = yaml.safe_load(file)
        return config
    except Exception as e:
        logging.error(f"Error loading config: {e}")
        raise e

def setup_logger(name, log_file=None, level=logging.INFO):
    """Sets up a logger with the specified name and level."""
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    handler = logging.StreamHandler()
    handler.setFormatter(formatter)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.addHandler(handler)

    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger

def ensure_directory(path):
    """
    Ensures that the directory for the given path exists.
    If the path is a GCS path (gs://), this is a no-op.
    """
    if path.startswith("gs://"):
        return

    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

def check_file_exists(path):
    """
    Checks if a file exists, supporting both local and GCS paths.
    """
    if path.startswith("gs://"):
        try:
            import gcsfs
            fs = gcsfs.GCSFileSystem()
            # GCSFileSystem often needs project/token, but in standard environments (vertex/gcloud)
            # it picks up default credentials.
            return fs.exists(path)
        except ImportError:
            logging.warning("gcsfs not installed, cannot check GCS path existence properly.")
            return True
        except Exception as e:
            logging.error(f"Error checking GCS path {path}: {e}")
            return False

    return os.path.exists(path)
