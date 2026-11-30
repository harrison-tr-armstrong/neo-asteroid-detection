import logging

logger = logging.getLogger(__name__)

logger.setLevel(logging.DEBUG)

if not logger.handlers:
   fh = logging.FileHandler("neo_api.log")
   fh.setLevel(logging.DEBUG)
   formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
   fh.setFormatter(formatter)
   logger.addHandler(fh)

