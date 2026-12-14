"""Shared guard so ported functions never silently ignore a MATLAB option they don't implement."""


def raise_if_unported(func_name: str, unported: dict, matlab_only: tuple) -> None:
    """`unported` is the function's **kwargs catch-all. A name listed in `matlab_only`
    (a real option of the MATLAB function with no Python equivalent) raises
    NotImplementedError; any other name is a plain typo -> TypeError."""
    for name in unported:
        if name in matlab_only:
            raise NotImplementedError(f"{func_name}: MATLAB option {name!r} is not ported (see PORTING_STATUS.md)")
        raise TypeError(f"{func_name}() got an unexpected keyword argument {name!r}")
