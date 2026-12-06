"""The errors that MTSEB raises.

Every error also inherits from the matching built-in error, so code that catches
``ValueError`` or ``FileNotFoundError`` keeps working.
"""


class MtsebError(Exception):
    """Base class of every MTSEB error."""


class MetadataError(MtsebError, ValueError):
    """A dataset or model metadata file is missing a field or has a wrong value."""


class DataNotFoundError(MtsebError, FileNotFoundError):
    """A dataset file is not in the data folder; download it first."""


class ChecksumError(MtsebError, ValueError):
    """A downloaded file does not match the checksum in its metadata file."""


class EmbeddingError(MtsebError, ValueError):
    """A model returned embeddings with a wrong shape or non-finite values."""


class CacheError(MtsebError, ValueError):
    """A cached embedding was built from different input than the input given now."""


class EnvironmentMismatchError(MtsebError, RuntimeError):
    """A model was run outside the virtual environment its metadata names."""
