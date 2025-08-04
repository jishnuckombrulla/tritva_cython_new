import logging
import os

storage_path = os.getenv('TRITVA_STORAGE_PATH')

def get_logger() -> logging.Logger:
    log_level = os.environ.get('LOG_LEVEL', 'DEBUG')
    numeric_log_level = getattr(logging, log_level.upper(), None)
    

    if not isinstance(numeric_log_level, int):
        raise ValueError('Invalid log level: %s' % log_level)
  

    logging.basicConfig(level=numeric_log_level)

    logger = logging.getLogger('vws')
    #logger.setLevel(numeric_log_level)

    formatter = logging.Formatter('%(asctime)s  - %(levelname)s - %(name)s - %(message)s')

    #handler = logging.StreamHandler()
    #handler.setFormatter(formatter)
    #logger.addHandler(handler)

    handler = logging.FileHandler(os.path.join(storage_path, 'vws-log.log'))
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    return logger
