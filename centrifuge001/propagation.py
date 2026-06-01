# Dependencies

import numpy as np

# Creating the functions to calculate sigma_pvg and sigma_sat

def sigma_pvg(w_dry, w_wet, rho_w):
    """
    Calculate the standard deviation of the pore volume measured by gravimetry (sigma_pvg).
    
    Parameters:
    w_dry (float): Dry weight of the sample.
    w_wet (float): Wet weight of the sample.
    rho_w (float): Density of water.
    
    Returns:
    float: Standard deviation of the vertical pressure profile.
    """
    # Pre defined constants
    sigma_rho   = 0.001 # grams/cm³
    sigma_w     = 0.005 # grams

    # Calculate each term in the error propagation formula for Vpp
    term1 = (1 / rho_w) * sigma_w
    term2 = (1 / rho_w) * sigma_w
    term3 = ((w_wet - w_dry) / np.power(rho_w, 2)) * sigma_rho
    return np.sqrt(np.power(term1, 2) + np.power(term2, 2) + np.power(term3, 2))

def sigma_sat(v_read, v_dead, pv, sigma_pv, sigma_vol = 0.25):
    """
    Calculate the standard deviation of saturation (sigma_sat).
    
    Parameters:
    v_read (float): Volume read from the sample.
    v_dead (float): Dead volume of the sample.
    pv (float): Pore volume of the sample.
    sigma_pv (float): Standard deviation of the pore volume.
    sigma_vol (float): Standard deviation of the volume, default is 0.25.
    
    Returns:
    float: Standard deviation of saturation.
    """  

    # Calculate each term in the error propagation formula for saturation
    term1 = -sigma_vol/pv
    term2 = sigma_vol/pv
    term3 = (v_read - v_dead) / np.power(pv, 2) * sigma_pv
    return np.sqrt(np.power(term1, 2) + np.power(term2, 2) + np.power(term3, 2))
