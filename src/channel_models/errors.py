class ChannelError(Exception):
    """The channel refused to verify, load, or run."""


class VerifyError(ChannelError):
    """deor's trusted verifier rejected the seed, or the signer is not allowed."""


class InputError(ChannelError):
    """The input document is not a batch of numeric rows for this model."""


class NotLoadedError(ChannelError):
    """The channel has no seed loaded."""
