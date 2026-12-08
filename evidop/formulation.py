"""Nominal composition checks for Mn-rich LMFP formulations."""

from decimal import Decimal, InvalidOperation

SUM_TOLERANCE = Decimal("0.00000001")
ELEMENT_SYMBOLS = frozenset(
    """
    H He
    Li Be B C N O F Ne
    Na Mg Al Si P S Cl Ar
    K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr
    Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe
    Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu
    Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn
    Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr
    Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og
    """.split()
)


def decimal(value, name):
    """Parse a finite decimal without introducing float rounding."""
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{name} must be a finite decimal") from exc
    if not number.is_finite():
        raise ValueError(f"{name} must be a finite decimal")
    return number


def coefficients(formulation):
    """Return the nonzero nominal M-site coefficients."""
    terms = formulation.get("m_site")
    if not isinstance(terms, dict) or not terms:
        raise ValueError("m_site must map element symbols to coefficients")
    result = {}
    for element, value in terms.items():
        if element not in ELEMENT_SYMBOLS:
            raise ValueError(f"Invalid element symbol: {element!r}")
        amount = decimal(value, element)
        if not 0 <= amount <= 1:
            raise ValueError(f"{element} must be between 0 and 1")
        if amount:
            result[element] = amount
    if "Mn" not in result or "Fe" not in result:
        raise ValueError("Both Mn and Fe must have positive coefficients")
    total = sum(result.values())
    if abs(total - 1) > SUM_TOLERANCE:
        raise ValueError(f"Nominal M-site coefficients sum to {total}, expected 1")
    return result


def validate(formulation, anchor=None):
    """Check the M-site sum, and optionally fixed Mn and element identities."""
    current = coefficients(formulation)
    result = {
        "sample_id": formulation.get("sample_id"),
        "m_site_total": str(sum(current.values())),
        "m_site": {element: str(value) for element, value in current.items()},
    }
    if anchor is not None:
        start = coefficients(anchor)
        if abs(current["Mn"] - start["Mn"]) > SUM_TOLERANCE:
            raise ValueError("The Mn coefficient must match the anchor")
        if set(current) != set(start):
            raise ValueError("The nonzero elements must match the anchor")
        result["anchor_id"] = anchor.get("sample_id")
        result["delta_from_anchor"] = {
            element: str(current[element] - start[element]) for element in current
        }
    return result
