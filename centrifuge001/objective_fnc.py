# Dependencies
import numpy as np
from scipy.interpolate import interp1d
from centrifuge001.correlations import BC_DR, CHEN2_DR, VG_DR, VG2_DR

# Objective function for parameter estimation in capillary pressure models

# Brooks-Corey model objective function
class PCCMatchObjective_BC:

    def __init__(self, cpr_model, b, pc_data=None, pc_error=None, limits=None, priors=None):

        self.cpr_model = cpr_model
        self.b = b
        self.pc_data = pc_data
        self.pc_error   = pc_error
        self.limits = limits
        if priors is not None:
            # Extract valid priors. 
            # The condition `p[0] == p[0]` is a standard trick to filter out np.nan 
            # because np.nan is the only value in Python that does not equal itself.
            valid_priors = [
                (i, p[0], p[1]) 
                for i, p in enumerate(priors) 
                if p[0] is not None and p[0] == p[0]
            ]

            # Pythonic way to check if a list is not empty (evaluates to True if it has items)
            if valid_priors:
                self.prior_idx = np.array([v[0] for v in valid_priors])
                self.prior_mu  = np.array([v[1] for v in valid_priors])
                self.prior_sig = np.array([v[2] for v in valid_priors])
                self.has_priors = True
            else:
                self.has_priors = False
        else:
            self.has_priors = False
        self.counter = 0

    def __call__(self, params):
        '''This function is called by the optimizer; calculate log_probability for emcee.'''
        return self.log_probability(params)

    # Define the log likelihood
    def log_likelihood(self, params):
        # sigma2 is the variance, self.pc_error is the standard deviation (sigma)
        sigma2 = self.pc_error ** 2
        
        # Calculate the residuals, which are already normalized by sigma
        residuals = self.residual(params)
        
        # N is the number of data points
        N = len(residuals)
        
        # Correct log-likelihood for Gaussian errors
        log_likelihood_value = -0.5 * np.sum(residuals ** 2) - 0.5 * N * np.log(2 * np.pi * sigma2)
        
        return log_likelihood_value

    # The fully vectorized log_prior:
    def log_prior(self, params):
        params_arr = np.asarray(params)

        # 1. Fast bounds check
        if not np.all((params_arr > self.limits[:, 0]) & (params_arr < self.limits[:, 1])):
            return -np.inf  

        # 2. Fast Gaussian prior calculation
        priori = 0.0
        if self.has_priors:
            p_val = np.array([params_arr[i] for i in self.prior_idx])
            priori = np.sum(
                -0.5 * ((p_val - self.prior_mu) / self.prior_sig) ** 2 
            )
        return priori

    # Define the log probability (log prior + log likelihood)
    def log_probability(self, params):
        lp = self.log_prior(params)
        # If the log prior is -inf, the parameters are invalid, so return -inf immediately
        if not np.isfinite(lp):
            return -np.inf
        
        # Otherwise, calculate and add the log likelihood
        return lp + self.log_likelihood(params)


    def residual( self, params ):
        '''This function is called by the caller; calculate mismatch vector.'''
        
        self.counter += 1

        # Build new capillary model from current parameters
        cpr_model = self.params_to_cprmodel( params )
        
        # Sw match
        # Ensure pc_data is not None and has the required attributes
        if self.pc_data is None:
            # Handle case where pc_data is missing
            raise ValueError("pc_data must be provided to calculate residuals.")

        swav_data = self.pc_data.swav.values
        Pc_data = self.pc_data.Pc.values
        
        # Create model Pc using 100 points from 0 to max(Pc_data)
        Pc_sim = np.linspace(0, Pc_data.max(), 100)
        
        # Calculate simulated fluid saturation (swf) and average water saturation (swav_sim)
        swf_sim = cpr_model.calc(Pc_sim)
        swav_sim = cpr_model.calc_av(swf_sim, self.b, Pc_sim)

        # Interpolate swav_simulation to measured Pc_data points
        # Ensure that Pc_data points are within the range of Pc_sim
        if not (Pc_data.min() >= Pc_sim.min() and Pc_data.max() <= Pc_sim.max()):
            # Handle cases where interpolation might fail (e.g., extrapolation needed)
            # For MCMC, returning a large residual (or -inf log_prob) is appropriate
            return np.full_like(swav_data, np.inf) # Indicate a bad fit

        g = interp1d(Pc_sim, swav_sim, kind='linear', fill_value="extrapolate")
        swav_sim_inter = g(Pc_data)

        # Calculate the normalized mismatch
        # Ensure self.pc_error is not zero to avoid division by zero
        if self.pc_error is None or self.pc_error == 0:
            raise ValueError("pc_error must be a non-zero value for normalization.")

        swav_mismatch = (swav_sim_inter - swav_data) / self.pc_error

        mismatch = swav_mismatch.flatten()
        
        return mismatch

    def params_to_cprmodel( self, params ):       
        swi, lbd, Pd = params
        
        cpr_model = BC_DR( swi, lbd, Pd)

        return cpr_model

# CHEN2 model objective function  
class PCCMatchObjective_CHEN2:

    def __init__(self, cpr_model, b, pc_data=None, pc_error=None, limits=None, priors=None):

        self.cpr_model = cpr_model
        self.b = b
        self.pc_data = pc_data
        self.pc_error   = pc_error
        self.limits = limits
        if priors is not None:
            # Extract valid priors. 
            # The condition `p[0] == p[0]` is a standard trick to filter out np.nan 
            # because np.nan is the only value in Python that does not equal itself.
            valid_priors = [
                (i, p[0], p[1]) 
                for i, p in enumerate(priors) 
                if p[0] is not None and p[0] == p[0]
            ]

            # Pythonic way to check if a list is not empty (evaluates to True if it has items)
            if valid_priors:
                self.prior_idx = np.array([v[0] for v in valid_priors])
                self.prior_mu  = np.array([v[1] for v in valid_priors])
                self.prior_sig = np.array([v[2] for v in valid_priors])
                self.has_priors = True
            else:
                self.has_priors = False
        else:
            self.has_priors = False
        self.counter = 0

    def __call__(self, params):
        '''This function is called by the optimizer; calculate log_probability for emcee.'''
        return self.log_probability(params)

    # Define the log likelihood
    def log_likelihood(self, params):
        # sigma2 is the variance, self.pc_error is the standard deviation (sigma)
        sigma2 = self.pc_error ** 2
        
        # Calculate the residuals, which are already normalized by sigma
        residuals = self.residual(params)
        
        # N is the number of data points
        N = len(residuals)
        
        # Correct log-likelihood for Gaussian errors
        log_likelihood_value = -0.5 * np.sum(residuals ** 2) - 0.5 * N * np.log(2 * np.pi * sigma2)
        
        return log_likelihood_value

    # Define the log prior

    # The fully vectorized log_prior:
    def log_prior(self, params):
        params_arr = np.asarray(params)

        # 1. Fast bounds check
        if not np.all((params_arr > self.limits[:, 0]) & (params_arr < self.limits[:, 1])):
            return -np.inf  

        # 2. Fast Gaussian prior calculation
        priori = 0.0
        if self.has_priors:
            p_val = np.array([params_arr[i] for i in self.prior_idx])
            priori = np.sum(
                -0.5 * ((p_val - self.prior_mu) / self.prior_sig) ** 2 
            )
        return priori

    # Define the log probability (log prior + log likelihood)
    def log_probability(self, params):
        lp = self.log_prior(params)
        # If the log prior is -inf, the parameters are invalid, so return -inf immediately
        if not np.isfinite(lp):
            return -np.inf
        
        # Otherwise, calculate and add the log likelihood
        return lp + self.log_likelihood(params)


    def residual( self, params ):
        '''This function is called by the caller; calculate mismatch vector.'''
        
        self.counter += 1

        # Build new capillary model from current parameters
        cpr_model = self.params_to_cprmodel( params )
        
        # Sw match
        # Ensure pc_data is not None and has the required attributes
        if self.pc_data is None:
            # Handle case where pc_data is missing
            raise ValueError("pc_data must be provided to calculate residuals.")

        swav_data = self.pc_data.swav.values
        Pc_data = self.pc_data.Pc.values
        
        # Create model Pc using 100 points from 0 to max(Pc_data)
        Pc_sim = np.linspace(0, Pc_data.max(), 100)
        
        # Calculate simulated fluid saturation (swf) and average water saturation (swav_sim)
        swf_sim = cpr_model.calc(Pc_sim)
        swav_sim = cpr_model.calc_av(swf_sim, self.b, Pc_sim)

        # Interpolate swav_simulation to measured Pc_data points
        # Ensure that Pc_data points are within the range of Pc_sim
        if not (Pc_data.min() >= Pc_sim.min() and Pc_data.max() <= Pc_sim.max()):
            # Handle cases where interpolation might fail (e.g., extrapolation needed)
            # For MCMC, returning a large residual (or -inf log_prob) is appropriate
            return np.full_like(swav_data, np.inf) # Indicate a bad fit

        g = interp1d(Pc_sim, swav_sim, kind='linear', fill_value="extrapolate")
        swav_sim_inter = g(Pc_data)

        # Calculate the normalized mismatch
        # Ensure self.pc_error is not zero to avoid division by zero
        if self.pc_error is None or self.pc_error == 0:
            raise ValueError("pc_error must be a non-zero value for normalization.")

        swav_mismatch = (swav_sim_inter - swav_data) / self.pc_error

        mismatch = swav_mismatch.flatten()
        
        return mismatch

    def params_to_cprmodel( self, params ):
        swi, alpha, beta, Pd = params
        
        cpr_model = CHEN2_DR( swi, alpha, beta, Pd)

        return cpr_model

# van Genuchten model objective function   
class PCCMatchObjective_VG:

    def __init__(self, cpr_model, b, pc_data=None, pc_error=None, limits=None, priors=None):
        self.cpr_model = cpr_model
        self.b = b
        self.pc_data = pc_data
        self.pc_error = pc_error # This is sigma
        self.limits = limits
        if priors is not None:
            # Extract valid priors. 
            # The condition `p[0] == p[0]` is a standard trick to filter out np.nan 
            # because np.nan is the only value in Python that does not equal itself.
            valid_priors = [
                (i, p[0], p[1]) 
                for i, p in enumerate(priors) 
                if p[0] is not None and p[0] == p[0]
            ]

            # Pythonic way to check if a list is not empty (evaluates to True if it has items)
            if valid_priors:
                self.prior_idx = np.array([v[0] for v in valid_priors])
                self.prior_mu  = np.array([v[1] for v in valid_priors])
                self.prior_sig = np.array([v[2] for v in valid_priors])
                self.has_priors = True
            else:
                self.has_priors = False
        else:
            self.has_priors = False
        self.counter = 0

    def __call__(self, params):
        '''This function is called by the optimizer; calculate log_probability for emcee.'''
        return self.log_probability(params)

    # Define the log likelihood
    def log_likelihood(self, params):
        # sigma2 is the variance, self.pc_error is the standard deviation (sigma)
        sigma2 = self.pc_error ** 2
        
        # Calculate the residuals, which are already normalized by sigma
        residuals = self.residual(params)
        
        # N is the number of data points
        N = len(residuals)
        
        # Correct log-likelihood for Gaussian errors
        log_likelihood_value = -0.5 * np.sum(residuals ** 2) - 0.5 * N * np.log(2 * np.pi * sigma2)
        
        return log_likelihood_value

    # The fully vectorized log_prior:
    def log_prior(self, params):
        params_arr = np.asarray(params)

        # 1. Fast bounds check
        if not np.all((params_arr > self.limits[:, 0]) & (params_arr < self.limits[:, 1])):
            return -np.inf  

        # 2. Fast Gaussian prior calculation
        priori = 0.0
        if self.has_priors:
            p_val = np.array([params_arr[i] for i in self.prior_idx])
            priori = np.sum(
                -0.5 * ((p_val - self.prior_mu) / self.prior_sig) ** 2 
            )
        return priori

    # Define the log probability (log prior + log likelihood)
    def log_probability(self, params):
        lp = self.log_prior(params)
        # If the log prior is -inf, the parameters are invalid, so return -inf immediately
        if not np.isfinite(lp):
            return -np.inf
        
        # Otherwise, calculate and add the log likelihood
        return lp + self.log_likelihood(params)

    def residual( self, params ):
        '''This function is called by the caller; calculate mismatch vector.'''
        
        self.counter += 1

        # Build new capillary model from current parameters
        cpr_model = self.params_to_cprmodel( params )
        
        # Sw match
        # Ensure pc_data is not None and has the required attributes
        if self.pc_data is None:
            # Handle case where pc_data is missing
            raise ValueError("pc_data must be provided to calculate residuals.")

        swav_data = self.pc_data.swav.values
        Pc_data = self.pc_data.Pc.values
        
        # Create model Pc using 100 points from 0 to max(Pc_data)
        Pc_sim = np.linspace(0, Pc_data.max(), 100)
        
        # Calculate simulated fluid saturation (swf) and average water saturation (swav_sim)
        swf_sim = cpr_model.calc(Pc_sim)
        swav_sim = cpr_model.calc_av(swf_sim, self.b, Pc_sim)

        # Interpolate swav_simulation to measured Pc_data points
        # Ensure that Pc_data points are within the range of Pc_sim
        if not (Pc_data.min() >= Pc_sim.min() and Pc_data.max() <= Pc_sim.max()):
            # Handle cases where interpolation might fail (e.g., extrapolation needed)
            # For MCMC, returning a large residual (or -inf log_prob) is appropriate
            return np.full_like(swav_data, np.inf) # Indicate a bad fit

        g = interp1d(Pc_sim, swav_sim, kind='linear', fill_value="extrapolate")
        swav_sim_inter = g(Pc_data)

        # Calculate the normalized mismatch
        # Ensure self.pc_error is not zero to avoid division by zero
        if self.pc_error is None or self.pc_error == 0:
            raise ValueError("pc_error must be a non-zero value for normalization.")

        swav_mismatch = (swav_sim_inter - swav_data) / self.pc_error

        mismatch = swav_mismatch.flatten()
        
        return mismatch

    def params_to_cprmodel( self, params ):
        alpha, m, n, Pd, swi = params
        
        cpr_model = VG_DR( alpha, m, n, Pd, swi)

        return cpr_model

# van Genuchten bimodal model objective function    
class PCCMatchObjective_VG2:

    def __init__(self, cpr_model, b, pc_data=None, pc_error=None, limits=None, priors=None):

        self.cpr_model = cpr_model
        self.b = b
        self.pc_data = pc_data
        self.pc_error   = pc_error
        self.limits = limits
        if priors is not None:
            # Extract valid priors. 
            # The condition `p[0] == p[0]` is a standard trick to filter out np.nan 
            # because np.nan is the only value in Python that does not equal itself.
            valid_priors = [
                (i, p[0], p[1]) 
                for i, p in enumerate(priors) 
                if p[0] is not None and p[0] == p[0]
            ]

            # Pythonic way to check if a list is not empty (evaluates to True if it has items)
            if valid_priors:
                self.prior_idx = np.array([v[0] for v in valid_priors])
                self.prior_mu  = np.array([v[1] for v in valid_priors])
                self.prior_sig = np.array([v[2] for v in valid_priors])
                self.has_priors = True
            else:
                self.has_priors = False
        else:
            self.has_priors = False
        self.counter = 0

    def __call__(self, params):
        '''This function is called by the optimizer; calculate log_probability for emcee.'''
        return self.log_probability(params)

    # Define the log likelihood
    def log_likelihood(self, params):
        # sigma2 is the variance, self.pc_error is the standard deviation (sigma)
        sigma2 = self.pc_error ** 2
        
        # Calculate the residuals, which are already normalized by sigma
        residuals = self.residual(params)
        
        # N is the number of data points
        N = len(residuals)
        
        # Correct log-likelihood for Gaussian errors
        log_likelihood_value = -0.5 * np.sum(residuals ** 2) - 0.5 * N * np.log(2 * np.pi * sigma2)
        
        return log_likelihood_value

    # Define the log prior

    # The fully vectorized log_prior:
    def log_prior(self, params):
        params_arr = np.asarray(params)

        # 1. Fast bounds check
        if not np.all((params_arr > self.limits[:, 0]) & (params_arr < self.limits[:, 1])):
            return -np.inf  
        
        #2. Check if swi < swt, which is a physical constraint for the model.
        if params_arr[7] >= params_arr[6]:
            return -np.inf  # Invalid parameters, return -inf for log prior

        # 3. Fast Gaussian prior calculation
        priori = 0.0
        if self.has_priors:
            p_val = np.array([params_arr[i] for i in self.prior_idx])
            priori = np.sum(
                -0.5 * ((p_val - self.prior_mu) / self.prior_sig) ** 2 
            )
        return priori


    # Define the log probability (log prior + log likelihood)
    def log_probability(self, params):
        lp = self.log_prior(params)
        # If the log prior is -inf, the parameters are invalid, so return -inf immediately
        if not np.isfinite(lp):
            return -np.inf
        
        # Otherwise, calculate and add the log likelihood
        return lp + self.log_likelihood(params)


    def residual( self, params ):
        '''This function is called by the caller; calculate mismatch vector.'''
        
        self.counter += 1

        # Build new capillary model from current parameters
        cpr_model = self.params_to_cprmodel( params )
        
        # Sw match
        # Ensure pc_data is not None and has the required attributes
        if self.pc_data is None:
            # Handle case where pc_data is missing
            raise ValueError("pc_data must be provided to calculate residuals.")

        swav_data = self.pc_data.swav.values
        Pc_data = self.pc_data.Pc.values
        
        # Create model Pc using 100 points from 0 to max(Pc_data)
        Pc_sim = np.linspace(0, Pc_data.max(), 100)
        
        # Calculate simulated fluid saturation (swf) and average water saturation (swav_sim)
        swf_sim = cpr_model.calc(Pc_sim)
        swav_sim = cpr_model.calc_av(swf_sim, self.b, Pc_sim)

        # Interpolate swav_simulation to measured Pc_data points
        # Ensure that Pc_data points are within the range of Pc_sim
        if not (Pc_data.min() >= Pc_sim.min() and Pc_data.max() <= Pc_sim.max()):
            # Handle cases where interpolation might fail (e.g., extrapolation needed)
            # For MCMC, returning a large residual (or -inf log_prob) is appropriate
            return np.full_like(swav_data, np.inf) # Indicate a bad fit

        g = interp1d(Pc_sim, swav_sim, kind='linear', fill_value="extrapolate")
        swav_sim_inter = g(Pc_data)

        # Calculate the normalized mismatch
        # Ensure self.pc_error is not zero to avoid division by zero
        if self.pc_error is None or self.pc_error == 0:
            raise ValueError("pc_error must be a non-zero value for normalization.")

        swav_mismatch = (swav_sim_inter - swav_data) / self.pc_error

        mismatch = swav_mismatch.flatten()
        
        return mismatch

    def params_to_cprmodel( self, params ):        
        alpha1, m1, n1, alpha2, m2, n2, w1, swi = params
               
        cpr_model = VG2_DR( alpha1, m1, n1, alpha2, m2, n2, w1, swi )

        return cpr_model