from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

setup(
    ext_modules=[
        Pybind11Extension(
            "safe_choir._native",
            ["native/bindings.cpp"],
            depends=["native/engine.h"],
            cxx_std=17,
        )
    ]
)
