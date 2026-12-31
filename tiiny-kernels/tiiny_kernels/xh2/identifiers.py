"""C++20 identifier rules shared by device configuration names and SM layouts."""

import re


_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_CPP_KEYWORDS = frozenset(
    """
    alignas alignof and and_eq asm auto bitand bitor bool break case catch char char8_t char16_t char32_t
    class compl concept const consteval constexpr constinit const_cast continue co_await co_return co_yield
    decltype default delete do double dynamic_cast else enum explicit export extern false float for friend
    goto if inline int long mutable namespace new noexcept not not_eq nullptr operator or or_eq private
    protected public register reinterpret_cast requires return short signed sizeof static static_assert
    static_cast struct switch template this thread_local throw true try typedef typeid typename union
    unsigned using virtual void volatile wchar_t while xor xor_eq
    """.split()
)


def check_cpp_identifier(name: str, kind: str = "identifier") -> str:
    if not isinstance(name, str) or not _IDENT_RE.fullmatch(name) or name in _CPP_KEYWORDS:
        raise ValueError(f"Invalid C++ {kind}: {name!r}")
    return name
