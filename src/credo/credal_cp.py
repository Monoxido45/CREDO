from __future__ import division

import numpy as np
from sklearn.base import BaseEstimator

from credo.epistemic_models import (
    MDN_model,
    GP_model,
    BART_model,
    DE_MDN_model,
    QuantileRegressionNN,
    QuantileRegressionNNEnsemble
)
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
import jax.random as jr
import jax.numpy as jnp
import warnings


def conformal_threshold(scores, alpha):
    """Split-conformal threshold: the k-th smallest score, k = ceil((n + 1)(1 - alpha)).

    Returns +inf when k > n, so that the interval is the whole real line.
    (Until the TMLR revision this was np.quantile(scores, k / n), whose linear interpolation
    returns a value between the k-th and (k+1)-th order statistics.)
    """
    scores = np.asarray(scores, dtype=float).ravel()
    n = scores.shape[0]
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return np.inf
    return np.partition(scores, k - 1)[k - 1]

class CredalCPRegressor(BaseEstimator):
    """
    CredalCPRegressor

    Credal Conformal Prediction regressor wrapper that constructs a nonconformity-score
    object around an existing fitted base model and stores configuration used to
    build credal sets.

    nc_type : string
        Type of nonconformity score to be used. Options include:
        - "Quantile": Quantile-based imprecise nonconformity score.

    base_model : string or fitted estimator
        String indicating the type of base model for Y given X to be used or a an already fitted estimator.

    alpha : float
        Significance level used when constructing credal sets or, when applicable,
        forwarded to the nc_score constructor. Typical values are in (0, 1).

    **kwargs
        Additional keyword arguments forwarded to the nc_score constructor.

    Attributes
    base_model : estimator
        The provided fitted base model.

    nc_score : object
        The instantiated nonconformity-score object returned by calling nc_score(...)
        during initialization. This object is expected to expose the methods used
        by the credal CP algorithm (e.g., methods to compute nonconformity scores,
        quantiles, or predictive sets), depending on the chosen scorer implementation.

    alpha : float
        Stored alpha value.

    Notes
    -----
    - This class does not itself fit the base_model; it expects base_model to be
      already trained. The nc_score is initialized with is_fitted=True for that reason.
    - The heuristic to decide whether to forward `alpha` to the nc_score constructor
      is: forward if "Quantile" appears in str(nc_score) OR base_model_type is True.
      This supports scorer classes that require an alpha parameter (for example,
      quantile-based scorers).
    - Any additional keyword arguments are passed directly to the nc_score constructor
      and may influence scorer behavior.

    Examples
    --------
    # Pseudocode example (replace with concrete implementations):
    # nc = QuantileNCScoreClass
    # fitted_model = some_fitted_regressor
    # credal = CredalCPRegressor(nc_score=nc, base_model=fitted_model, alpha=0.1)
    """
    def __init__(
        self,
        nc_type,
        base_model,
        alpha,
        adaptive_gamma=True,
        is_fitted=False,
        gamma = 0.1,
    ):
        self.nc_type = nc_type
        self.base_model = base_model
        self.is_fitted = is_fitted

        # metadata about the provided base_model
        # Simplify: require sklearn estimators to be instantiated (instances of BaseEstimator).
        # If a user passes an estimator class, raise an informative error.
        if isinstance(base_model, type) and issubclass(base_model, BaseEstimator):
            raise ValueError("Please pass an instantiated sklearn estimator (an instance of BaseEstimator), not an estimator class.")
        self.base_model_type = None
        self.base_is_sklearn = False
        self.base_is_fitted = False
        self.gamma = gamma
        self.adaptive_gamma = adaptive_gamma

        # case 2: an sklearn Estimator instance
        if isinstance(base_model, BaseEstimator):
            self.base_model = base_model
            self.base_is_sklearn = True
            self.base_is_fitted = is_fitted
            self.base_model_type = "sklearn_fitted_estimator" if self.base_is_fitted else "sklearn_unfitted_estimator"

        # case 3: non-sklearn object
        else:
            self.base_model = base_model
            self.base_is_sklearn = False
            self.base_is_fitted = False
            self.base_model_type = "string_unfitted"
        # checking if base model is fitted
        self.alpha = alpha
    
    def fit(self, 
            X, 
            y,
            nn_type="MC_Dropout",
            proportion_train=0.7,
            n_models = 15,
            epochs=500,
            lr=0.001,
            gamma=0.99,
            batch_size=32,
            step_size=5,
            weight_decay=0,
            verbose=0,
            patience=15,
            scale=False,
            random_seed_split=0,
            random_seed_fit=1250,
            n_MCMC=2000,
            base_model_type = None,
            activation_sigma = "softplus",
            kernel = None,
            heuristic_gamma = "log",
            k = None,
            dropout_during_fit = True,
            **fit_params):
        self.nn_type = nn_type
        if self.base_is_sklearn and not self.base_is_fitted:
            print("Fitting sklearn base model")
            self.base_model.fit(X, y, **fit_params)
            self.base_is_fitted = True
            self.base_model_type = base_model_type
            
        elif not self.base_is_sklearn and self.base_model_type == "string_unfitted":
            # MDN + Dropout or other BNN approximations
            if self.base_model == "MDN" and self.nn_type == "MC_Dropout":
                print("Fitting MC Dropout MDN model")
                self.base_model_type = "MDN"
                self.base_model = MDN_model(
                    input_shape = X.shape[1],
                   **fit_params
                )

                self.base_model.fit(
                    X,
                    y,
                    proportion_train=proportion_train,
                    epochs=epochs,
                    lr=lr,
                    gamma=gamma,
                    batch_size=batch_size,
                    step_size=step_size,
                    weight_decay=weight_decay,
                    verbose=verbose,
                    patience=patience,
                    scale=scale,
                    random_seed_split=random_seed_split,
                    random_seed_fit=random_seed_fit,
                )
                self.base_is_fitted = True

            elif self.base_model == "MDN" and self.nn_type == "Ensemble":
                print("Fitting Deep Ensemble MDN model")
                self.base_model_type = "MDN"
                self.base_model = DE_MDN_model(
                    input_shape = X.shape[1],
                    n_models = n_models,
                     **fit_params
                )

                self.base_model.fit(
                    X,
                    y,
                    proportion_train=proportion_train,
                    n_epochs=epochs,
                    lr=lr,
                    gamma=gamma,
                    batch_size=batch_size,
                    step_size=step_size,
                    weight_decay=weight_decay,
                    patience=patience,
                    scale=scale,
                    random_seed_split=random_seed_split,
                    random_seed_fit=random_seed_fit,
                )

            elif self.base_model == "QNN" and self.nn_type == "MC_Dropout":
                print("Fitting MC Dropout Quantile Neural Network model")
                self.base_model_type = "QNN"
                self.base_model = QuantileRegressionNN(
                    input_size = X.shape[1],
                    alpha = self.alpha,
                   **fit_params
                )

                self.base_model.fit(
                    X,
                    y,
                    epochs=epochs,
                    lr=lr,
                    scheduler_gamma=gamma,
                    batch_size=batch_size,
                    scheduler_step=step_size,
                    weight_decay=weight_decay,
                    verbose=verbose,
                    patience=patience,
                    split_random_state=random_seed_split,
                    fit_random_state=random_seed_fit,
                    dropout_during_fit=dropout_during_fit,
                )
                self.base_is_fitted = True
            
            elif self.base_model == "QNN" and self.nn_type == "Ensemble":
                print("Fitting Ensemble Quantile Neural Network model")
                self.base_model_type = "QNN"

                self.base_model = QuantileRegressionNNEnsemble(
                    input_size = X.shape[1],
                    alpha = self.alpha,
                    n_models = n_models,
                    **fit_params
                )

                self.base_model.fit(
                    X,
                    y,
                    epochs=epochs, 
                    lr=lr, 
                    scheduler_gamma=gamma, 
                    batch_size=batch_size, 
                    scheduler_step=step_size, 
                    weight_decay=weight_decay, 
                    verbose=verbose, 
                    patience=patience, 
                    split_random_state=random_seed_split, 
                    fit_random_state=random_seed_fit, 
                    )
                self.base_is_fitted = True 
                
            # Analytic GP (slow for large datasets)
            elif self.base_model == "GP":
                print("Fitting Gaussian Process model")
                self.base_model_type = "GP"
                self.base_model = GP_model(
                    kernel=kernel,
                   **fit_params
                )

                self.base_model.fit(
                    X,
                    y,
                    scale = scale,
                    random_state=random_seed_fit,
                    activation_sigma = activation_sigma,
                )
                self.base_is_fitted = True
            
            # BART model
            elif self.base_model == "BART":
                print("Fitting BART model")
                self.base_model_type = "BART"
                self.base_model = BART_model(
                   **fit_params
                )

                self.base_model.fit(
                    X,
                    y,
                    n_sample=n_MCMC, 
                    random_seed=random_seed_fit
                )
                self.base_is_fitted = True
        
        else:
          self.base_model_type = base_model_type

        if self.adaptive_gamma:
            self.fit_gamma(
                X,
                heuristic = heuristic_gamma,
                k = k,
                )
        return self
    
    def calibrate(
            self, 
            X_calib, 
            y_calib,
            random_seed_calib=0,
            N_samples_MC=300,
            eps = 1e-5,
            gamma_max = 0.75,
            gamma_min = None,
            tau = 1,
            ):
        """
        Fit posterior over parametric family then creates imprecise quantiles as the modified conformal scores.
        Parameters
        ----------
        X_calib : array-like, shape (n_samples, n_features)
            Calibration data features.

        y_calib : array-like, shape (n_samples,)
            Calibration data targets.

        Returns
        -------
        self : object
            Returns self.
        """
        if self.adaptive_gamma:
            gamma_quantiles = self.compute_gamma(X_calib, eps = eps, gamma_max = gamma_max, tau = tau, gamma_min = gamma_min)
        else:
            gamma_quantiles = self.gamma * np.ones(len(X_calib))

        self.rng = np.random.default_rng(random_seed_calib)
        # predict() reuses this number of endpoint draws by default: the conformal guarantee
        # needs the same envelope procedure for calibration and test points.
        self.N_samples_MC = N_samples_MC
        # For this, use mixture quantile to derive the vector of quantiles to be used for each x
        if self.base_model_type == "MDN" and self.nn_type == "MC_Dropout":
            # obtaining samples from posterior for each x_calib
            pi_calib, mu_calib, sigma_calib = self.base_model.predict_mcdropout(
                X_calib, 
                num_samples = N_samples_MC,
                )

            self.pi_calib = pi_calib
            self.mu_calib = mu_calib
            # using samples to obtain quantile vector for each x_calib
            if self.nc_type == "Quantile":
                lower_q = self.alpha / 2
                upper_q = 1 - self.alpha / 2
                i = 0
                q_low_raw, q_upp_raw = [], []

                for x in tqdm(X_calib, desc="Calibrating Credal CP with MC Dropout MDN"):
                    pi_chosen = pi_calib[:, i, :]
                    mu_chosen = mu_calib[:, i, :]
                    sigma_chosen = sigma_calib[:, i, :]

                    q_grid = self.base_model.mixture_quantile(
                    [lower_q, upper_q], 
                    pi_chosen, 
                    mu_chosen, 
                    sigma_chosen,
                    rng= self.rng,
                    return_scale=True,
                    )

                    self.q_grid = q_grid

                    # obtaining lower and upper quantiles for the current x
                    q_low_raw.append(np.quantile(q_grid[:, 0], gamma_quantiles[i]/2))
                    q_upp_raw.append(np.quantile(q_grid[:, 1], 1 - gamma_quantiles[i]/2))
                    i += 1
                
                q_low_raw = np.array(q_low_raw)
                q_upp_raw = np.array(q_upp_raw)
                # with lower and upper quantiles, we can compute the modified nonconformity scores
                self.nc_scores = np.maximum(q_low_raw - y_calib, y_calib - q_upp_raw)
                n = len(self.nc_scores)
                self.cutoff = conformal_threshold(self.nc_scores, self.alpha)
        
        elif self.base_model_type == "MDN" and self.nn_type == "Ensemble":
            # obtaining samples from posterior for each x_calib
            pi_calib, mu_calib, sigma_calib = self.base_model.predict_ensemble(
                X_calib,
                )
        
            # using samples to obtain quantile vector for each x_calib
            if self.nc_type == "Quantile":
                lower_q = self.alpha / 2
                upper_q = 1 - self.alpha / 2
                i = 0
                q_low_raw, q_upp_raw = [], []

                for x in tqdm(X_calib, desc="Calibrating Credal CP with Ensemble MDN"):
                    pi_chosen = pi_calib[:, i, :]
                    mu_chosen = mu_calib[:, i, :]
                    sigma_chosen = sigma_calib[:, i, :]

                    q_grid = self.base_model.mixture_quantile(
                    [lower_q, upper_q], 
                    pi_chosen, 
                    mu_chosen, 
                    sigma_chosen,
                    rng= self.rng,
                    )

                    # obtaining lower and upper quantiles for the current x
                    q_low_raw.append(np.quantile(q_grid[:, 0], gamma_quantiles[i]/2))
                    q_upp_raw.append(np.quantile(q_grid[:, 1], 1 - gamma_quantiles[i]/2))
                    i += 1
                
                q_low_array = np.array(q_low_raw)
                q_upp_array = np.array(q_upp_raw)

                # with lower and upper quantiles, we can compute the modified nonconformity scores
                self.nc_scores = np.maximum(q_low_array - y_calib, 
                                            y_calib - q_upp_array)
                n = len(self.nc_scores)
                self.cutoff = conformal_threshold(self.nc_scores, self.alpha)
        
        elif self.base_model_type == "QNN" and self.nn_type == "MC_Dropout":
            if self.nc_type == "Quantile":
                q_low_grid, q_upp_grid = self.base_model.predict(
                    X_calib,
                    n_mc = N_samples_MC,
                )

                if self.adaptive_gamma:
                    q_low_raw = np.array([np.quantile(q_low_grid[i, :], gamma_quantiles[i]/2) for i in range(len(X_calib))])
                    q_upp_raw = np.array([np.quantile(q_upp_grid[i, :], 1 - gamma_quantiles[i]/2) for i in range(len(X_calib))])
                else:
                    q_low_raw = np.quantile(q_low_grid, self.gamma/2, axis=1)
                    q_upp_raw = np.quantile(q_upp_grid, 1 - self.gamma/2, axis=1)

                # with lower and upper quantiles, we can compute the modified nonconformity scores
                self.nc_scores = np.maximum(q_low_raw - y_calib, y_calib - q_upp_raw)
                n = len(self.nc_scores)
                self.cutoff = conformal_threshold(self.nc_scores, self.alpha)
                                          
        elif self.base_model_type == "QNN" and self.nn_type == "Ensemble":
            if self.nc_type == "Quantile":
                q_low_grid, q_upp_grid = self.base_model.predict_ensemble(
                    X_calib,
                )

                if self.adaptive_gamma:
                    q_low_raw = np.array([np.quantile(q_low_grid[i, :], gamma_quantiles[i]/2) for i in range(len(X_calib))])
                    q_upp_raw = np.array([np.quantile(q_upp_grid[i, :], 1 - gamma_quantiles[i]/2) for i in range(len(X_calib))])
                else:
                    q_low_raw = np.quantile(q_low_grid, self.gamma/2, axis=1)
                    q_upp_raw = np.quantile(q_upp_grid, 1 - self.gamma/2, axis=1)

                # with lower and upper quantiles, we can compute the modified nonconformity scores
                self.nc_scores = np.maximum(q_low_raw - y_calib, y_calib - q_upp_raw)
                n = len(self.nc_scores)
                self.cutoff = conformal_threshold(self.nc_scores, self.alpha)    
        
        elif self.base_model_type == "GP":
            if self.nc_type == "Quantile":
                lower_q = self.alpha / 2
                upper_q = 1 - self.alpha / 2

                q_low_grid, q_upp_grid = self.base_model.predict_quantiles(
                    X_calib,
                    quantiles=[lower_q, upper_q],
                    key=jr.PRNGKey(random_seed_calib),
                    n_MC = N_samples_MC,
                )

                # obtaining lower and upper quantiles for each x_calib
                if self.adaptive_gamma:
                    # For adaptive, we still need a loop, but use jnp.quantile
                    q_low_raw = np.array([jnp.quantile(q_low_grid[:, i], gamma_quantiles[i]/2) for i in range(len(X_calib))])
                    q_upp_raw = np.array([jnp.quantile(q_upp_grid[:, i], 1 - gamma_quantiles[i]/2) for i in range(len(X_calib))])
                else:
                    q_low_raw = np.array(jnp.quantile(q_low_grid, self.gamma/2, axis=0))
                    q_upp_raw = np.array(jnp.quantile(q_upp_grid, 1 - self.gamma/2, axis=0))

                # with lower and upper quantiles, we can compute the modified nonconformity scores
                self.nc_scores = np.maximum(q_low_raw - y_calib, y_calib - q_upp_raw)
                n = len(self.nc_scores)
                self.cutoff = conformal_threshold(self.nc_scores, self.alpha)
        
        elif self.base_model_type == "BART":
            # obtaining samples from the posterior for each x_calib
            if self.nc_type == "Quantile":
                lower_q = self.alpha / 2
                upper_q = 1 - self.alpha / 2
                
                q_samples = self.base_model.sample_quantiles_from_posterior(
                    X_calib,
                    quantile_levels=[lower_q, upper_q],
                    random_seed=random_seed_calib,
                )

                q_low_grid = q_samples[:, :, 0]
                q_upp_grid = q_samples[:, :, 1]

                # obtaining lower and upper quantiles for each x_calib
                q_low_raw = np.quantile(q_low_grid, self.gamma/2, axis=0)
                q_upp_raw = np.quantile(q_upp_grid, 1 - self.gamma/2, axis=0)

                # obtaining lower and upper quantiles for each x_calib
                if self.adaptive_gamma:
                    q_low_raw = np.array([np.quantile(q_low_grid[:, i], gamma_quantiles[i]/2) for i in range(len(X_calib))])
                    q_upp_raw = np.array([np.quantile(q_upp_grid[:, i], 1 - gamma_quantiles[i]/2) for i in range(len(X_calib))])
                else:
                    q_low_raw = np.quantile(q_low_grid, self.gamma/2, axis=0)
                    q_upp_raw = np.quantile(q_upp_grid, 1 - self.gamma/2, axis=0)

                # with lower and upper quantiles, we can compute the modified nonconformity scores
                self.nc_scores = np.maximum(q_low_raw - y_calib, y_calib - q_upp_raw)
                n = len(self.nc_scores)
                self.cutoff = conformal_threshold(self.nc_scores, self.alpha)
        
        # saving adaptive gamma quantiles for use in prediction
        self.gamma_quantiles = gamma_quantiles
        self.gamma_max = gamma_max
        self.gamma_min = gamma_min
        self.tau = tau

        return self.cutoff
    
    # adaptive K with respect to the sample size
    def fit_gamma(self, X, C_base=6.672, heuristic = "exp", k = None):
        self.scaler_x = StandardScaler().fit(X)
        # standardizing XStandardScaler()
        X_scaled = self.scaler_x.transform(X)

        # fixing k according to dimmensionalyty of X and sample size
        if k is None:
            n, d = X.shape
            if heuristic == "exp":
                k = int(np.ceil(C_base * (n**(4/(4 + d)))))
            elif heuristic == "log":
                k = int(np.ceil(d * np.log(n)))
        else:
            k = int(k)
        

        print(f"Fitting gamma model with k={k} neighbors for adaptive gamma")
        self.gamma_model = NearestNeighbors(n_neighbors=k).fit(X_scaled)

        distances, indices = self.gamma_model.kneighbors(X_scaled)

        # storing the last distance
        last_neighbor_dist = distances[:, -1]

        # computing quantile on gammas
        self.q_lo_gamma = np.quantile(last_neighbor_dist, 0.5)
        self.q_hi_gamma = np.quantile(last_neighbor_dist, 0.95)
        return self
    
    @staticmethod
    def sigma(u):
        return 1 / (1 + np.exp(-u))
    
    def compute_gamma(self, X, eps = 1e-5, gamma_max = 0.75, tau = 1, gamma_min = None):
        X_scaled = self.scaler_x.transform(X)
        distances, indices = self.gamma_model.kneighbors(X_scaled)# Use log to handle the high-dimensional distance scaling
        last_neighbor_dist = np.log1p(distances[:, -1]) 
        q_lo = np.log1p(self.q_lo_gamma)
        q_hi = np.log1p(self.q_hi_gamma)

        scarce_score = (last_neighbor_dist - q_lo) / (q_hi - q_lo + eps)
        if gamma_min is None:
            gamma_min = self.gamma
        else:
            gamma_min = max(gamma_min, 0.01) # Ensure gamma_min is not too close to zero
        gamma_values = gamma_max - ((gamma_max - gamma_min) * self.sigma(scarce_score/tau))

        return gamma_values

    def predict(
            self,
            X_test,
            n_samples=None,
            conformalize = True,
            disentangle=False,
            random_seed_test = 45,
            eps = 1e-5,
            ):
        """
        Interval prediction using the fitted base model.

        Parameters
        ----------
        X_test : array-like, shape (n_samples, n_features)
            Test data features.

        Returns
        -------
        y_pred : array-like, shape (n_samples,)
            Predicted values.
        """
        # Use the same number of endpoint draws as calibrate(). (Until the TMLR revision the
        # default was 500 while the experiments calibrated with 1000, so calibration and test
        # envelopes came from different procedures.)
        if n_samples is None:
            n_samples = self.N_samples_MC
        elif n_samples != self.N_samples_MC and self.base_model_type in ("MDN", "QNN", "GP") \
                and not (self.base_model_type in ("MDN", "QNN") and self.nn_type == "Ensemble"):
            warnings.warn(
                f"predict() uses n_samples={n_samples} endpoint draws but calibrate() used "
                f"N_samples_MC={self.N_samples_MC}; the conformal guarantee requires the same "
                "envelope procedure for calibration and test points."
            )

        if self.adaptive_gamma:
            gamma_quantiles = self.compute_gamma(
                X_test, 
                eps = eps, 
                gamma_max = self.gamma_max,
                tau = self.tau, 
                gamma_min = self.gamma_min,
                )
        else:
            gamma_quantiles = self.gamma * np.ones(len(X_test))
        
        self.gamma_quantiles = gamma_quantiles

        if self.base_model_type == "MDN" and self.nn_type == "MC_Dropout":
            pi_test, mu_test, sigma_test = self.base_model.predict_mcdropout(
                X_test, 
                num_samples = n_samples,
                )
            
            if self.nc_type == "Quantile":
                # formulating lower and upper quantiles for each x_test
                lower_q = self.alpha / 2
                upper_q = 1 - self.alpha / 2
                i = 0
                q_low_pred, q_upp_pred = [], []
                if disentangle:
                    aleatoric_unc = []
                self.sigma_list = []

                for x in X_test:
                    pi_chosen = pi_test[:, i, :]
                    mu_chosen = mu_test[:, i, :]
                    sigma_chosen = sigma_test[:, i, :]
                    self.sigma_list.append(sigma_chosen)

                    q_grid = self.base_model.mixture_quantile(
                    [lower_q, upper_q], 
                    pi_chosen, 
                    mu_chosen, 
                    sigma_chosen,
                    rng= self.rng,
                    )
                    
                    # obtaining lower and upper quantiles for the current x
                    q_low_pred.append(np.quantile(q_grid[:, 0], gamma_quantiles[i]/2))
                    q_upp_pred.append(np.quantile(q_grid[:, 1], 1 - gamma_quantiles[i]/2))
                    if disentangle:
                        aleatoric_unc.append(np.mean(q_grid[:, 1] - q_grid[:, 0]))
                    i += 1
                
                q_low_array = np.array(q_low_pred)
                q_upp_array = np.array(q_upp_pred)
                if conformalize:
                    lower_cp = q_low_array - self.cutoff
                    upper_cp = q_upp_array + self.cutoff
                else:
                    lower_cp = q_low_array
                    upper_cp = q_upp_array

                y_pred = np.column_stack((lower_cp, upper_cp))
                if disentangle:
                    total_unc = q_upp_array - q_low_array
                    aleatoric_unc = np.array(aleatoric_unc)
                    epistemic_unc = total_unc - aleatoric_unc
                    return y_pred, aleatoric_unc, epistemic_unc

                return y_pred
        
        elif self.base_model_type == "MDN" and self.nn_type == "Ensemble":
            pi_test, mu_test, sigma_test = self.base_model.predict_ensemble(
                X_test,
                )
            if self.nc_type == "Quantile":
                self.sigma_list = []
                # formulating lower and upper quantiles for each x_test
                lower_q = self.alpha / 2
                upper_q = 1 - self.alpha / 2
                i = 0
                q_low_pred, q_upp_pred = [], []

                if disentangle:
                    aleatoric_unc = []

                for x in X_test:
                    pi_chosen = pi_test[:, i, :]
                    mu_chosen = mu_test[:, i, :]
                    sigma_chosen = sigma_test[:, i, :]
                    self.sigma_list.append(sigma_chosen)

                    # generating quantiles
                    q_grid = self.base_model.mixture_quantile(
                    [lower_q, upper_q], 
                    pi_chosen, 
                    mu_chosen, 
                    sigma_chosen,
                    rng= self.rng,
                    )

                    # obtaining lower and upper quantiles for the current x
                    q_low_pred.append(np.quantile(q_grid[:, 0], gamma_quantiles[i]/2))
                    q_upp_pred.append(np.quantile(q_grid[:, 1], 1 - gamma_quantiles[i]/2))
                    if disentangle:
                        aleatoric_unc.append(np.mean(q_grid[:, 1] - q_grid[:, 0]))

                    i += 1

                q_low_array = np.array(q_low_pred)
                q_upp_array = np.array(q_upp_pred)

                if conformalize:
                    lower_cp = q_low_array - self.cutoff
                    upper_cp = q_upp_array + self.cutoff
                else:
                    lower_cp = q_low_array
                    upper_cp = q_upp_array
                
                y_pred = np.column_stack((lower_cp, upper_cp))
                if disentangle:
                    total_unc = q_upp_array - q_low_array
                    aleatoric_unc = np.array(aleatoric_unc)
                    epistemic_unc = total_unc - aleatoric_unc
                    return y_pred, aleatoric_unc, epistemic_unc
                return y_pred
        
        elif self.base_model_type == "QNN" and self.nn_type == "MC_Dropout":
                if self.nc_type == "Quantile":
                    q_low_grid, q_upp_grid = self.base_model.predict(
                        X_test,
                        n_mc = n_samples,
                    )
    
                    if disentangle:
                        aleatoric_unc = np.mean(q_upp_grid - q_low_grid, axis=1)
    
                    # obtaining lower and upper quantiles for each x_calib
                    if self.adaptive_gamma:
                        q_low_list = []
                        q_upp_list = []
                        for i in range(len(X_test)):
                            q_low_list.append(np.quantile(q_low_grid[i, :], gamma_quantiles[i]/2))
                            q_upp_list.append(np.quantile(q_upp_grid[i, :], 1 - gamma_quantiles[i]/2))
                        q_low_pred = np.array(q_low_list)
                        q_upp_pred = np.array(q_upp_list)
                    else:
                        q_low_pred = np.quantile(q_low_grid, self.gamma/2, axis=1)
                        q_upp_pred = np.quantile(q_upp_grid, 1 - self.gamma/2, axis=1)
    
                    lower_cp = q_low_pred - self.cutoff
                    upper_cp = q_upp_pred + self.cutoff
    
                    y_pred = np.column_stack((lower_cp, upper_cp))
                    if disentangle:
                        total_unc = q_upp_pred - q_low_pred
                        aleatoric_unc = np.array(aleatoric_unc)
                        epistemic_unc = total_unc - aleatoric_unc
                        return y_pred, aleatoric_unc, epistemic_unc
                    return y_pred
                
        elif self.base_model_type == "QNN" and self.nn_type == "Ensemble":
            if self.nc_type == "Quantile":
                q_low_grid, q_upp_grid = self.base_model.predict_ensemble(
                    X_test,
                )

                if disentangle:
                    aleatoric_unc = np.mean(q_upp_grid - q_low_grid, axis=1)

                # obtaining lower and upper quantiles for each x_calib
                if self.adaptive_gamma:
                    q_low_pred = np.array([np.quantile(q_low_grid[i, :], gamma_quantiles[i]/2) for i in range(len(X_test))])
                    q_upp_pred = np.array([np.quantile(q_upp_grid[i, :], 1 - gamma_quantiles[i]/2) for i in range(len(X_test))])
                else:
                    q_low_pred = np.quantile(q_low_grid, self.gamma/2, axis=1)
                    q_upp_pred = np.quantile(q_upp_grid, 1 - self.gamma/2, axis=1)

                lower_cp = q_low_pred - self.cutoff
                upper_cp = q_upp_pred + self.cutoff

                y_pred = np.column_stack((lower_cp, upper_cp))
                if disentangle:
                    total_unc = q_upp_pred - q_low_pred
                    aleatoric_unc = np.array(aleatoric_unc)
                    epistemic_unc = total_unc - aleatoric_unc
                    return y_pred, aleatoric_unc, epistemic_unc
                return y_pred

        elif self.base_model_type == "GP":
            if self.nc_type == "Quantile":
                q_low_grid, q_upp_grid = self.base_model.predict_quantiles(
                    X_test,
                    quantiles=[self.alpha / 2, 1 - self.alpha / 2],
                    key=jr.PRNGKey(random_seed_test),
                    n_MC=n_samples,
                )

                if disentangle:
                    aleatoric_unc = np.mean(q_upp_grid - q_low_grid, axis=0)

                # obtaining lower and upper quantiles for each x_calib
                if self.adaptive_gamma:
                    q_low_pred = np.array([np.quantile(q_low_grid[:, i], gamma_quantiles[i]/2) for i in range(len(X_test))])
                    q_upp_pred = np.array([np.quantile(q_upp_grid[:, i], 1 - gamma_quantiles[i]/2) for i in range(len(X_test))])
                else:
                    q_low_pred = np.quantile(q_low_grid, self.gamma/2, axis=0)
                    q_upp_pred = np.quantile(q_upp_grid, 1 - self.gamma/2, axis=0)

                lower_cp = q_low_pred - self.cutoff
                upper_cp = q_upp_pred + self.cutoff

                y_pred = np.column_stack((lower_cp, upper_cp))
                if disentangle:
                    total_unc = q_upp_pred - q_low_pred
                    epistemic_unc = total_unc - aleatoric_unc
                    return y_pred, aleatoric_unc, epistemic_unc
                return y_pred
        
        elif self.base_model_type == "BART":
            if self.nc_type == "Quantile":
                q_samples = self.base_model.sample_quantiles_from_posterior(
                    X_test,
                    quantile_levels=[self.alpha / 2, 1 - self.alpha / 2],
                    random_seed=None,
                )

                q_low_grid = q_samples[:, :, 0]
                q_upp_grid = q_samples[:, :, 1]

                if disentangle:
                    aleatoric_unc = np.mean(q_upp_grid - q_low_grid, axis=0)

                # obtaining lower and upper quantiles for each x_calib
                if self.adaptive_gamma:
                    q_low_pred = np.array([np.quantile(q_low_grid[:, i], gamma_quantiles[i]/2) for i in range(len(X_test))])
                    q_upp_pred = np.array([np.quantile(q_upp_grid[:, i], 1 - gamma_quantiles[i]/2) for i in range(len(X_test))])
                else:
                    q_low_pred = np.quantile(q_low_grid, self.gamma/2, axis=0)
                    q_upp_pred = np.quantile(q_upp_grid, 1 - self.gamma/2, axis=0)

                lower_cp = q_low_pred - self.cutoff
                upper_cp = q_upp_pred + self.cutoff

                y_pred = np.column_stack((lower_cp, upper_cp))
                if disentangle:
                    total_unc = q_upp_pred - q_low_pred
                    epistemic_unc = total_unc - aleatoric_unc
                    return y_pred, aleatoric_unc, epistemic_unc
                return y_pred
