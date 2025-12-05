# calculate VEC, delta S mix, delta H mix, Tm, omega, delta r, gamma, delta kai pauling, bulk modulus, shear modulus

# load some source about the element properties like mixing enthalpy, radius, electronegativity, etc.
import pandas as pd
import numpy as np

enthalpy_db = 'Enthalpy_mix.csv'
properties_db = 'elemental_propertieses.csv'
df_enthalpy = pd.read_csv(enthalpy_db, index_col='symbol')
df_properties = pd.read_csv(properties_db, index_col='symbol')

from pymatgen.core import Composition

def calculate_Hmix(formatted_c: Composition):
    """delta H mix = Sigma 4*Hij*ci*cj"""
    c = formatted_c.fractional_composition.get_el_amt_dict()
    Hmix = 0
    try:
        for el, amt in c.items():
            for el2, amt2 in c.items():
                if el != el2:
                    Hmix += 2 * df_enthalpy.loc[el, el2] * amt * amt2 # the multiplier 2 is because the the for loop is double counting
    except KeyError:
        return
    return Hmix

def calculate_VEC(formatted_c: Composition):
    """VEC = sum(ci*Zi)"""
    c = formatted_c.fractional_composition.get_el_amt_dict()
    VEC = 0
    for el, amt in c.items():
        VEC += amt * df_properties.loc[el, 'VEC']
    return VEC

def calculate_delta_VEC(formatted_c: Composition):
    """sqrl(sigma(ci*(Zi-Zbar)^2))"""
    c = formatted_c.fractional_composition.get_el_amt_dict()
    Zbar = 0
    for el, amt in c.items():
        Zbar += amt * df_properties.loc[el, 'VEC']
    delta_VEC = 0
    for el, amt in c.items():
        VEC = df_properties.loc[el, 'VEC']
        delta_VEC += amt * (VEC - Zbar) ** 2
    return np.sqrt(delta_VEC)


def calculate_Smix(formatted_c: Composition):
    """delta S mix = -R*Sigma(ci*ln(ci))"""
    import numpy as np
    c = formatted_c.fractional_composition.get_el_amt_dict()
    R = 8.314
    Smix = 0
    for el, amt in c.items():
        Smix += amt * np.log(amt)
    return -R * Smix

def calculate_Tm(formatted_c: Composition):
    """Tm = Sigma(ci*Tm_i)"""
    c = formatted_c.fractional_composition.get_el_amt_dict()
    Tm = 0
    for el, amt in c.items():
        Tm += amt * df_properties.loc[el, 'Melting_point_K']
    return Tm

def calculate_omega(Tm, Smix, Hmix):
    """omega = Tm * delta S mix / |delta H mix|"""
    if not all([Tm, Smix, Hmix]):
        return
    return Tm * Smix / abs(Hmix) / 1000

def calculate_delta_r(formatted_c: Composition):
    """delta r = 100 * sqrt(sigma(ci*(1-ri/rbar)^2)) where rbar = sigma(ci*ri)"""
    c = formatted_c.fractional_composition.get_el_amt_dict()
    rbar = 0
    for el, amt in c.items():
        rbar += amt * df_properties.loc[el, 'Atomic_radius_calculated']
    delta_r = 0
    for el, amt in c.items():
        delta_r += amt * (1 - df_properties.loc[el, 'Atomic_radius_calculated'] / rbar) ** 2
    return 100 * np.sqrt(delta_r)

def calculate_gamma(formatted_c: Composition):
    """ommit"""
    c = formatted_c.fractional_composition.get_el_amt_dict()
    rbar = 0
    radius_ls = []
    for el, amt in c.items():
        radius = df_properties.loc[el, 'Atomic_radius_calculated']
        rbar += amt * radius
        radius_ls.append(radius)
    r_s = min(radius_ls)
    r_l = max(radius_ls)
    gamma = (1 - np.sqrt(((r_s + rbar) ** 2 - rbar ** 2) / (r_s + rbar) **2)) / (1 - np.sqrt(((r_l + rbar) ** 2 - rbar ** 2) / (r_l + rbar) **2))
    return gamma
        
def calculate_kai_pauling(formatted_c: Composition):
    """sqrt(sigma(ci(kaii - kaibar) ** 2))"""
    c = formatted_c.fractional_composition.get_el_amt_dict()
    kaibar = 0
    for el, amt in c.items():
        kai = df_properties.loc[el, 'Pauling_EN']
        kaibar += amt * kai
    kai_pauling = 0
    for el, amt in c.items():
        en = df_properties.loc[el, 'Pauling_EN']
        kai_pauling += amt * (en - kaibar) ** 2
    return np.sqrt(kai_pauling)

def calculate_bulk_modulus(formatted_c: Composition):
    """B = Sigma(ci * Bi)"""
    c = formatted_c.fractional_composition.get_el_amt_dict()
    K = 0
    for el, amt in c.items():
        K += amt * df_properties.loc[el, 'Bulk_modulus_GPa']
    return K

def calculate_shear_modulus(formatted_c: Composition):
    """G = Sigma(ci * Gi)"""
    c = formatted_c.fractional_composition.get_el_amt_dict()
    G = 0
    for el, amt in c.items():
        G += amt * df_properties.loc[el, 'Sheer_modulus_GPa']
    return G

def calculate_shear_to_bulk(shear, bulk):
    if not all([shear, bulk]):
        return
    return shear / bulk

def calculate_softening(Tm, t=298):
    if not Tm:
        return
    soft = t / Tm
    return soft

# TODO: write test module for the functions
# comp = Composition('Al0.2Co0.2Cr0.2Cu0.2Fe0.2')
# print(f'calculate_Hmix: {calculate_Hmix(comp)}')
# print(f'calculate_VEC: {calculate_VEC(comp)}')
# print(f'calculate_Smix: {calculate_Smix(comp)}')
# print(f'calculate_Tm: {calculate_Tm(comp)}')
# print(f'calculate_omega: {calculate_omega(calculate_Tm(comp), calculate_Smix(comp), calculate_Hmix(comp))}')
# print(f'calculate_delta_r: {calculate_delta_r(comp)}')
# print(f'calculate_gamma: {calculate_gamma(comp)}')
# print(f'calculate_kai_pauling: {calculate_kai_pauling(comp)}')


def calculatep(comp):
    """phase features"""
    Hmix = calculate_Hmix(comp)
    VEC = calculate_VEC(comp)
    Smix = calculate_Smix(comp)
    Tm = calculate_Tm(comp)
    omega = calculate_omega(Tm, Smix, Hmix)
    delta_r = calculate_delta_r(comp)
    gamma = calculate_gamma(comp)
    kai_pauling = calculate_kai_pauling(comp)
    return {
        'composition': str(comp),
        'deltaHmix': Hmix,
        'deltaSmix': Smix,
        'Tm': Tm,
        'VEC': VEC,
        'omega': omega,
        'deltar': delta_r,
        'gamma': gamma,
        'chi_pauling': kai_pauling
    }

def calculatey(comp):
    """yield strength features"""
    Hmix = calculate_Hmix(comp)
    VEC = calculate_VEC(comp)
    sigma_VEC = calculate_delta_VEC(comp)
    Smix = calculate_Smix(comp)
    Tm = calculate_Tm(comp)
    omega = calculate_omega(Tm, Smix, Hmix)
    delta_r = calculate_delta_r(comp)
    gamma = calculate_gamma(comp)
    kai_pauling = calculate_kai_pauling(comp)
    K = calculate_bulk_modulus(comp)
    G = calculate_shear_modulus(comp)
    return {
        'composition': str(comp),
        'deltaHmix': Hmix,
        'deltaSmix': Smix,
        'Tm': Tm,
        'VEC': VEC,
        # 'sigma_VEC': sigma_VEC,
        'omega': omega,
        'deltar': delta_r,
        'gamma': gamma,
        'chi_pauling': kai_pauling,
        'Bulk_modulus': K,
        'Shear_modulus': G
    }

def calculated(comp):
    """ductility features"""
    Hmix = calculate_Hmix(comp)
    VEC = calculate_VEC(comp)
    Smix = calculate_Smix(comp)
    Tm = calculate_Tm(comp)
    omega = calculate_omega(Tm, Smix, Hmix)
    delta_r = calculate_delta_r(comp)
    gamma = calculate_gamma(comp)
    kai_pauling = calculate_kai_pauling(comp)
    K = calculate_bulk_modulus(comp)
    G = calculate_shear_modulus(comp)
    gk = calculate_shear_to_bulk(G, K)
    softening = calculate_softening(Tm)
    return {
        'composition': str(comp),
        'deltaHmix': Hmix,
        'deltaSmix': Smix,
        'Tm': Tm,
        'VEC': VEC,
        'omega': omega,
        'deltar': delta_r,
        'gamma': gamma,
        'chi_pauling': kai_pauling,
        'Bulk_modulus': K,
        'Shear_modulus': G,
        'G/K': gk,
        'softening': softening
    }



def with_phase(f):
    df_phase = pd.read_csv(f)
    comps = [Composition(comp) for comp in df_phase['composition']]
    phases = df_phase.iloc[:, 1].to_list()
    ls = []
    for comp, phase in zip(comps, phases):
        d = calculatep(comp)
        d.update({'phase': phase})
        ls.append(d)
    df = pd.DataFrame(ls)
    df.dropna(inplace=True, how='any')
    return df

def with_ys(f):
    df_ys = pd.read_csv(f)
    comps = [Composition(comp) for comp in df_ys['composition']]
    ls = []
    for comp in comps:
        d = calculatey(comp)
        ls.append(d)
    df = pd.DataFrame(ls)
    df = pd.concat([df_ys[['yield_strength_mpa', 'grain_size_um']], df], axis=1)
    df.dropna(inplace=True, how='any')
    return df

def with_duc(f):
    df_duc = pd.read_csv(f)
    comps = [Composition(comp) for comp in df_duc['composition_cleaned']]
    ls = []
    for comp in comps:
        d = calculated(comp)
        ls.append(d)
    df = pd.DataFrame(ls)
    df = pd.concat([df_duc.reset_index(drop=True), df], axis=1)
    df.dropna(inplace=True, how='any')
    return df

import sys
if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python calculate_phy_chem_prop.py <input_file>")
        sys.exit(1)

    input_file = sys.argv[1]
    type_ = sys.argv[2]
    features_d = {
        'p': with_phase,
        'y': with_ys,
        'd': with_duc
    }
    print(f'You are processing file {input_file} with func {features_d[type_].__name__}\n')
    df = features_d[type_](input_file)
    file_name = input_file.replace('.csv', '')
    output = f'{file_name}_wp.csv'
    df.to_csv(output, index=False)
    print(f'Check you output {output}')