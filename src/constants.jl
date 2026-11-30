module Constants

export GevInvTofm, fmGeV

"""
    GevInvTofm

ħc in GeV·fm (PDG), the conversion factor from GeV⁻¹ to fm: 1 GeV⁻¹ = 0.197327 fm.
"""
const GevInvTofm = 0.197327

"""
    fmGeV

1/(ħc), the conversion factor from fm to GeV⁻¹: 1 fm = 5.068 GeV⁻¹.
"""
const fmGeV = 1 / GevInvTofm

end # module Constants
