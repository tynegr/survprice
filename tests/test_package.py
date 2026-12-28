from importlib.resources import files

import survprice


def test_package_declares_inline_types() -> None:
    assert files(survprice).joinpath("py.typed").is_file()
