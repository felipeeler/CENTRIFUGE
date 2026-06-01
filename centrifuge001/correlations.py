
"""
correlations.py
========
This module provides a library of four parametric correlations for simulating the first drainage process in centrifuge experiments. 
The correlations are designed to compute water saturation (Sw) as a function of capillary pressure (Pc) for porous media, 
with support for both direct and averaged calculations. All correlations are implemented with Numba JIT acceleration for performance.

Correlations included:
    - BC (Brooks & Corey): Brooks, R. H., & Corey, A. T. (1964). Hydraulic Properties of Porous Media and Their Relation to 
        Drainage Design. Transactions of the ASAE, 7(1), 26-0028. https://doi.org/10.13031/2013.40684
    - CHEN2 (Chen Second Model): A modified version of Chen, Z., Liu, H., & Yao, J. (1992). New Capillary Pressure Models 
        for Parameter Estimation to Interpret Centrifuge Data. 221-228. https://doi.org/10.2118/24045-MS
    - VG (Unimodal van Genuchten): van Genuchten, M. Th. (1980). A Closed-form Equation for Predicting the Hydraulic 
        Conductivity of Unsaturated Soils. Soil Science Society of America Journal, 44(5), 892-898. https://doi.org/10.2136/sssaj1980.03615995004400050002x
    - VG2 (Bimodal van Genuchten): Implements an extended van Genuchten model for bimodal pore size distributions, following Durner (1994).
        Hydraulic conductivity estimation for soils with heterogeneous pore structure. Water Resources Research, 30(2), 211-223. https://doi.org/10.1029/93WR02676
Each correlation is provided as a class with methods for local saturation calculation (`calc`) and average saturation calculation (`calc_av`) 
The average saturation calculation uses numerical integration to compute the average saturation over a range of capillary pressures as desbribed
by Forbes, P. (1994). Simple And Accurate Methods For Converting Centrifuge Data Into Drainage And Imbibition Capillary Pressure Curves. 
The Log Analyst, 35(04). https://onepetro.org/petrophysics/article/170846/Simple-And-Accurate-Methods-For-Converting

Convenience functions (`correlation_BC`, `correlation_CHEN2`, `correlation_VG`, `correlation_VG2`) are also provided for easy correlation evaluation given parameter dictionaries.
Dependencies:
    - numpy
    - numba

Usage:
    Import the desired correlation class or function and provide the required parameters and capillary pressure array.
"""

# Required imports
from numba import int64, float64, jit
from numba.experimental import jitclass
import numpy as np

# Brooks & Corey
@jit(nopython=True)
def calc_sw_bc_dr(swi, lamda, Pd, Pc):

    Pc_low = Pc[Pc <= Pd]
    Pc_high = Pc[Pc > Pd]
    sw_low = np.ones(len(Pc_low))
    sw_high = (Pd/Pc_high)**lamda * (1 - swi) + swi
    sw = np.concatenate((sw_low, sw_high), axis=0)

    return sw

@jit(nopython=True)
def calc_swav_bc_dr(swi, lamda, Pd, b, Pc, n=1000):
    x = np.linspace(0.0, 1.0, n)
    const = (1.0 + np.power(1 - b, 0.5))/2.0
    i = 0
    sw_av = np.zeros(len(Pc))

    for pc1 in Pc:
        x_pc1 = x*pc1
        sw_xpc1 = calc_sw_bc_dr(swi, lamda, Pd, x_pc1)
        y= sw_xpc1/np.power(1.0-b*x, 0.5)
        sw_av[i]= const*np.trapezoid(y, x)
        i += 1

    return sw_av

spec = [

    (  'swi'      ,    float64     ),
    (  'lbd'      ,    float64     ),
    (  'Pd'       ,    float64     ),
    (  'Pc'       ,    float64[:]  ),
    (  'b'        ,    float64     ),
    (  'n'        ,      int64     ),
    (  'sw'       ,    float64[:]  ),
    (  'swf'      ,    float64[:]  ),
    (  'swm'      ,    float64[:]  ),
    (  'x'        ,    float64[:]  ),
    (  'const'    ,    float64     ),
    (  'i'        ,      int64     ),
    (  'sw_low'   ,    float64[:]  ),
    (  'sw_high'  ,    float64[:]  ),
    (  'Pc_low'   ,    float64[:]  ),
    (  'Pc_high'  ,    float64[:]  ),
    (  'x_pc1'    ,    float64[:]  ),
    (  'sw_xpc1'  ,    float64[:]  ),
    (  'y'        ,    float64[:]  ),
    (  'sw_av'    ,    float64[:]  ),

]

# Brooks & Corey with JIT compilation
@jitclass(spec)
class BC_DR_JIT():
    def __init__(self, swi, lbd, Pd=0):
        
        self.swi = swi
        self.lbd = lbd
        self.Pd  = Pd

        if not (0.0 <= swi <= 1.0):
            raise ValueError("swi must be in the range (0.0, 1.0)")
        if not (0.0 <= lbd <= 10.0):
            raise ValueError("lbd must be in the range (0.0, 10.0)")
        if not (0.0 <= Pd <= 1.0):
            raise ValueError("Pd must be in the range (0.0, 1.0)")

    def calc(self, Pc):

        swi     = self.swi
        lbd     = self.lbd
        Pd      = self.Pd
        sw = calc_sw_bc_dr(swi, lbd, Pd, Pc)
        
        return sw

    def calc_av(self, swf, b, Pc, n=1000):
        self.swf = swf
        self.Pc = Pc
        self.b = b
        self.n = n
        swm = calc_swav_bc_dr(self.swi, self.lbd, self.Pd, b, Pc)
        return swm

# Brooks & Corey Python wrapper class
class BC_DR:
    def __init__(self, swi, lbd, Pd=0):
        self.swi = swi
        self.lbd = lbd
        self.Pd = Pd
        self.model = BC_DR_JIT(swi, lbd, Pd)

    def __reduce__(self):
        return (BC_DR, (self.swi, self.lbd, self.Pd))

    def calc(self, Pc):
        return self.model.calc(Pc)

    def calc_av(self, swf, b, Pc, n=1000):
        return self.model.calc_av(swf, b, Pc, n)

# Chen Second Model (CHEN2)
@jit(nopython=True)
def calc_sw_chen_dr(swi, alpha, beta, Pd, Pc):

    Pc_low = Pc[Pc <= Pd]
    Pc_high = Pc[Pc > Pd]
    sw_low = np.ones(len(Pc_low))
    sw_high = (1+alpha*swi*np.power(Pc_high-Pd, beta))/(1+alpha*np.power(Pc_high-Pd, beta))
    sw = np.concatenate((sw_low, sw_high), axis=0)

    return sw

@jit(nopython=True)
def calc_swav_chen_dr(swi, alpha, beta, Pd, b, Pc, n=1000):
    x = np.linspace(0.0, 1.0, n)
    const = (1.0 + np.power(1 - b, 0.5))/2.0
    i = 0
    sw_av = np.zeros(len(Pc))

    for pc1 in Pc:
        x_pc1 = x*pc1
        sw_xpc1 = calc_sw_chen_dr(swi, alpha, beta, Pd, x_pc1)
        y= sw_xpc1/np.power(1.0-b*x, 0.5)
        sw_av[i]= const*np.trapezoid(y, x)
        i += 1

    return sw_av

spec = [

    (  'swi'      ,    float64     ),
    (  'alpha'    ,    float64     ),
    (  'beta'     ,    float64     ),
    (  'Pd'       ,    float64     ),
    (  'Pc'       ,    float64[:]  ),
    (  'b'        ,    float64     ),
    (  'n'        ,      int64     ),
    (  'sw'       ,    float64[:]  ),
    (  'swf'      ,    float64[:]  ),
    (  'swm'      ,    float64[:]  ),
    (  'x'        ,    float64[:]  ),
    (  'const'    ,    float64     ),
    (  'i'        ,      int64     ),
    (  'sw_low'   ,    float64[:]  ),
    (  'sw_high'  ,    float64[:]  ),
    (  'Pc_low'   ,    float64[:]  ),
    (  'Pc_high'  ,    float64[:]  ),
    (  'x_pc1'    ,    float64[:]  ),
    (  'sw_xpc1'  ,    float64[:]  ),
    (  'y'        ,    float64[:]  ),
    (  'sw_av'    ,    float64[:]  ),

]

# Chen Second Model with JIT compilation
@jitclass(spec)
class CHEN2_DR_JIT():
    def __init__(self, swi, alpha, beta, Pd=0):
        
        self.swi = swi
        self.alpha = alpha
        self.beta = beta
        self.Pd  = Pd

        if not (0.0 <= swi <= 1.0):
            raise ValueError("swi must be in the range (0.0, 1.0)")
        if not (0.0 <= alpha <= 10.0):
            raise ValueError("alpha must be in the range (0.0, 10.0)")
        if not (0.0 <= beta <= 10.0):
            raise ValueError("beta must be in the range (0.0, 10.0)")
        if not (0.0 <= Pd <= 1.0):
            raise ValueError("Pd must be in the range (0.0, 1.0)")

    def calc(self, Pc):

        swi     = self.swi
        alpha   = self.alpha
        beta    = self.beta
        Pd      = self.Pd
        sw = calc_sw_chen_dr(swi, alpha, beta, Pd, Pc)
        
        return sw

    def calc_av(self, swf, b, Pc, n=1000):
        self.swf = swf
        self.Pc = Pc
        self.b = b
        self.n = n
        swm = calc_swav_chen_dr(self.swi, self.alpha, self.beta, self.Pd, b, Pc)
        return swm

# Chen Second Model Python wrapper class
class CHEN2_DR:
    def __init__(self, swi, alpha, beta, Pd=0):
        self.swi = swi
        self.alpha = alpha
        self.beta = beta
        self.Pd = Pd
        self.model = CHEN2_DR_JIT(swi, alpha, beta, Pd)

    def __reduce__(self):
        return (CHEN2_DR, (self.swi, self.alpha, self.beta, self.Pd))

    def calc(self, Pc):
        return self.model.calc(Pc)

    def calc_av(self, swf, b, Pc, n=1000):
        return self.model.calc_av(swf, b, Pc, n)
    

# Unimodal van Genuchten (VG)
@jit(nopython=True)
def calc_sw_vg_dr(alpha, m, n, Pd, swi, Pc):

    Pc_low = Pc[Pc <= Pd]
    Pc_high = Pc[Pc > Pd]
    sw_low = np.ones(len(Pc_low))
    sw_high = np.power(1 + np.power(alpha * (Pc_high), n), -m) * (1 - swi) + swi
    sw = np.concatenate((sw_low, sw_high), axis=0)

    return sw

@jit(nopython=True)
def calc_swav_vg_dr(alpha, m, n, Pd, swi, b, Pc, j=1000):
    x = np.linspace(0.0, 1.0, j)
    const = (1.0 + np.power(1 - b, 0.5))/2.0
    i = 0
    sw_av = np.zeros(len(Pc))

    for pc1 in Pc:
        x_pc1 = x*pc1
        sw_xpc1 = calc_sw_vg_dr(alpha, m, n, Pd, swi, x_pc1)
        y= sw_xpc1/np.power(1.0-b*x, 0.5)
        sw_av[i]= const*np.trapezoid(y, x)
        i += 1

    return sw_av

spec = [

    (  'alpha'    ,    float64     ),
    (  'm'        ,    float64     ),
    (  'n'        ,    float64     ),
    (  'Pd'       ,    float64     ),
    (  'swi'      ,    float64     ),
    (  'Pc'       ,    float64[:]  ),
    (  'b'        ,    float64     ),
    (  'j'        ,      int64     ),
    (  'sw'       ,    float64[:]  ),
    (  'swd'      ,    float64[:]  ),
    (  'swf'      ,    float64[:]  ),
    (  'swm'      ,    float64[:]  ),
    (  'x'        ,    float64[:]  ),
    (  'const'    ,    float64     ),
    (  'i'        ,      int64     ),
    (  'sw_low'   ,    float64[:]  ),
    (  'sw_high'  ,    float64[:]  ),
    (  'Pc_low'   ,    float64[:]  ),
    (  'Pc_high'  ,    float64[:]  ),
    (  'x_pc1'    ,    float64[:]  ),
    (  'sw_xpc1'  ,    float64[:]  ),
    (  'y'        ,    float64[:]  ),
    (  'sw_av'    ,    float64[:]  ),

]

# Unimodal van Genuchten with JIT compilation
@jitclass(spec)
class VG_DR_JIT():
    def __init__(self, alpha, m, n, Pd, swi):
        
        self.alpha = alpha
        self.m = m
        self.n = n
        self.Pd  = Pd
        self.swi = swi

        if not (0.0 <= alpha <= 10.0):
            raise ValueError("alpha must be in the range (0.0, 10.0)")
        if not (0.0 <= m <= 10.0):
            raise ValueError("m must be in the range (0.0, 10.0)")
        if not (0.0 <= n <= 10.0):
            raise ValueError("n must be in the range (0.0, 10.0)")
        if not (0.0 <= Pd <= 1.0):
            raise ValueError("Pd must be in the range (0.0, 1.0)")
        if not (0.0 <= swi <= 1.0):
            raise ValueError("swi must be in the range (0.0, 1.0)")

    def calc(self, Pc):

        alpha   = self.alpha
        m       = self.m
        n       = self.n
        Pd      = self.Pd
        swi     = self.swi
        sw = calc_sw_vg_dr(alpha, m, n, Pd, swi, Pc)
        
        return sw

    def calc_av(self, swf, b, Pc, j=1000):
        self.swf = swf
        self.Pc = Pc
        self.b = b
        self.j = j
        swm = calc_swav_vg_dr(self.alpha, self.m, self.n, self.Pd, self.swi, b, Pc)
        return swm

# Unimodal van Genuchten Python wrapper class
class VG_DR:
    def __init__(self, alpha, m, n, Pd, swi):
        self.alpha = alpha
        self.m = m
        self.n = n
        self.Pd = Pd
        self.swi = swi
        self.model = VG_DR_JIT(alpha, m, n, Pd, swi)

    def __reduce__(self):
        return (VG_DR, (self.alpha, self.m, self.n, self.Pd, self.swi))

    def calc(self, Pc):
        return self.model.calc(Pc)

    def calc_av(self, swf, b, Pc, j=1000):
        return self.model.calc_av(swf, b, Pc, j)
    

# Bimodal van Genuchten (VG2)
# This model extends the unimodal van Genuchten model to handle bimodal pore size distributions.
@jit(nopython=True)
def calc_sw_vg2_dr(alpha1, m1, n1, alpha2, m2, n2, w1, swi, Pc):

    w2 = 1 - w1
    se1 = np.power(1 + np.power(alpha1 * Pc, n1), -m1)
    se2 = np.power(1 + np.power(alpha2 * Pc, n2), -m2)
    sw = (w1 * se1 + w2 * se2) * (1 - swi) + swi

    return sw

@jit(nopython=True)
def calc_swav_vg2_dr(alpha1, m1, n1, alpha2, m2, n2, w1, swi, b, Pc, j=1000):
    x = np.linspace(0.0, 1.0, j)
    const = (1.0 + np.power(1 - b, 0.5))/2.0
    i = 0
    sw_av = np.zeros(len(Pc))

    for pc1 in Pc:
        x_pc1 = x*pc1
        sw_xpc1 = calc_sw_vg2_dr(alpha1, m1, n1, alpha2, m2, n2, w1, swi, x_pc1)
        y= sw_xpc1/np.power(1.0-b*x, 0.5)
        sw_av[i]= const*np.trapezoid(y, x)
        i += 1

    return sw_av

spec = [

    (  'alpha1'     ,    float64     ),
    (  'm1'         ,    float64     ),
    (  'n1'         ,    float64     ),
    (  'alpha2'     ,    float64     ),
    (  'm2'         ,    float64     ),
    (  'n2'         ,    float64     ),
    (  'w1'         ,    float64     ),
    (  'swi'        ,    float64     ),
    (  'Pc'         ,    float64[:]  ),
    (  'b'          ,    float64     ),
    (  'j'          ,    int64       ),
    (  'sw'         ,    float64[:]  ),
    (  'swd'        ,    float64[:]  ),
    (  'swf'        ,    float64[:]  ),
    (  'swm'        ,    float64[:]  ),
    (  'x'          ,    float64[:]  ),
    (  'const'      ,    float64     ),
    (  'i'          ,    int64       ),
    (  'x_pc1'      ,    float64[:]  ),
    (  'sw_xpc1'    ,    float64[:]  ),
    (  'y'          ,    float64[:]  ),
    (  'sw_av'      ,    float64[:]  ),

]

# Bimodal van Genuchten with JIT compilation
@jitclass(spec)
class VG2_DR_JIT():
    def __init__(self, alpha1, m1, n1, alpha2, m2, n2, w1, swi):
        
        self.alpha1 = alpha1
        self.m1 = m1
        self.n1 = n1
        self.alpha2 = alpha2
        self.m2 = m2
        self.n2 = n2
        self.w1 = w1
        self.swi = swi

        if not (0.0 < alpha1 <= 10.0):
            raise ValueError("alpha1 must be in the range (0.0, 10.0)")
        if not (0.0 < m1 <= 10.0):
            raise ValueError("m1 must be in the range (0.0, 10.0)")
        if not (1.0 <= n1 <= 10.0):
            raise ValueError("n1 must be in the range (1.0, 10.0)")
        if not (0.0 < alpha2 <= 10.0):
            raise ValueError("alpha2 must be in the range (0.0, 10.0)")
        if not (0.0 < m2 <= 10.0):
            raise ValueError("m2 must be in the range (0.0, 10.0)")
        if not (1.0 <= n2 <= 10.0):
            raise ValueError("n2 must be in the range (1.0, 10.0)")
        if not (0.0 <= w1 <= 1.0):
            raise ValueError("w1 must be in the range (0.0, 1.0)")
        if not (0.0 <= swi <= 1.0):
            raise ValueError("swi must be in the range (0.0, 1.0)")
        
    def calc(self, Pc):

        alpha1   = self.alpha1
        m1       = self.m1
        n1       = self.n1
        alpha2   = self.alpha2
        m2       = self.m2
        n2       = self.n2
        w1       = self.w1
        swi      = self.swi
        sw = calc_sw_vg2_dr(alpha1, m1, n1, alpha2, m2, n2, w1, swi, Pc)
        
        return sw

    def calc_av(self, swf, b, Pc, j=1000):
        alpha1 = self.alpha1
        m1       = self.m1
        n1       = self.n1
        alpha2   = self.alpha2
        m2       = self.m2
        n2       = self.n2
        w1       = self.w1
        swi      = self.swi
        self.swf = swf
        self.Pc = Pc
        self.b = b
        self.j = j
        swm = calc_swav_vg2_dr(alpha1, m1, n1, alpha2, m2, n2, w1, swi, b, Pc, j)
        return swm

# Bimodal van Genuchten Python wrapper class
class VG2_DR:
    def __init__(self,alpha1, m1, n1, alpha2, m2, n2, w1, swi):
        self.alpha1 = alpha1
        self.m1 = m1
        self.n1 = n1
        self.alpha2 = alpha2
        self.m2 = m2
        self.n2 = n2
        self.w1 = w1
        self.swi = swi
        self.model = VG2_DR_JIT(alpha1, m1, n1, alpha2, m2, n2, w1, swi)

    def __reduce__(self):
        return (VG2_DR, (self.alpha1, self.m1, self.n1, self.alpha2, self.m2, self.n2, self.w1, self.swi))

    def calc(self, Pc):
        return self.model.calc(Pc)

    def calc_av(self, swf, b, Pc, j=1000):
        return self.model.calc_av(swf, b, Pc, j)

# Convenience functions for correlation evaluation
def correlation_BC(params, b, Pc):
    swi = params['swi']
    lbd = params['lbd']
    Pd = params['Pd']
    
    cpr_model = BC_DR(swi.value, lbd.value, Pd.value)
    swf = cpr_model.calc(Pc)
    swav = cpr_model.calc_av(swf, b, Pc)
    
    return swf, swav

def correlation_CHEN2(params, b, Pc):
    swi = params['swi']
    alpha = params['alpha']
    beta = params['beta']
    Pd = params['Pd']
    
    cpr_model = CHEN2_DR(swi.value, alpha.value, beta.value, Pd.value)
    swf = cpr_model.calc(Pc)
    swav = cpr_model.calc_av(swf, b, Pc)
    
    return swf, swav

def correlation_VG(params, b, Pc):
    swi = params['swi']
    alpha = params['alpha']
    m = params['m']
    n = params['n']
    Pd = params['Pd']
    
    cpr_model = VG_DR(alpha.value, m.value, n.value, Pd.value, swi.value)
    swf = cpr_model.calc(Pc)
    swav = cpr_model.calc_av(swf, b, Pc)
    
    return swf, swav

def correlation_VG2(params, b, Pc):
    alpha1 = params['alpha1']
    m1 = params['m1']
    n1 = params['n1']
    alpha2 = params['alpha2']
    m2 = params['m2']
    n2 = params['n2']
    w1 = params['w1']
    swi = params['swi']
    
    cpr_model = VG2_DR(alpha1.value, m1.value, n1.value, alpha2.value, m2.value, n2.value, w1.value, swi.value)
    swf = cpr_model.calc(Pc)
    swav = cpr_model.calc_av(swf, b, Pc)
    
    return swf, swav