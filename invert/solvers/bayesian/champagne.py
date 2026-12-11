import logging

import mne
import numpy as np

from ..base import BaseSolver, InverseOperator, SolverMeta
from .sbl_core import GammaUpdateRule, _cholesky_inv, sbl_iterate

logger = logging.getLogger(__name__)
EPSILON = 1e-10


def _sensor_precision(covariance):
    """Discard unresolved sensor directions before they corrupt sensitivities."""
    precision = _cholesky_inv(covariance)
    tolerance = len(covariance) * np.finfo(float).eps
    if np.linalg.norm(covariance, 1) * np.linalg.norm(precision, 1) * tolerance < 1:
        return precision
    values, vectors = np.linalg.eigh(covariance)
    keep = values > values.max() * tolerance
    return (vectors[:, keep] / values[keep]) @ vectors[:, keep].T


class SolverChampagne(BaseSolver):
    """Class for Champagne inverse solution (MacKay, Convexity Bound, LowSNR).

    Notes
    -----
    LowSNR uses the squared column norm in the source update (Hashemi
    et al., NeuroImage 239, 118309, Eq. 29). Select Convexity for the
    former LowSNR behavior. Column norms are evaluated in noise-whitened
    coordinates, extending the unit-noise equation to colored noise.
    Convergence uses relative squared posterior change on a stable active set.

    Learned noise and source updates use the same posterior. Full noise
    solves the FUN covariance equation (Hashemi et al., Joint Learning
    of Full-structure Noise, Eqs. 12–13). Select Convexity with full
    noise for the joint FUN update. MacKay with full noise combines a
    MacKay source step with the FUN noise step. Diagonal noise remains
    available for applications requiring independent sensor noise.
    Homoscedastic noise uses the scalar restriction of the same MM bound.

    AR-EM and TEM are approximate temporal variants. Both use a spatial
    posterior and summed temporal Mahalanobis energy. AR-EM smooths a
    lag-one correlation estimate instead of optimizing the full temporal
    likelihood. TEM normalizes a regularized empirical temporal moment.
    Neither computes the full spatiotemporal posterior.

    References
    ----------
    [1] Cai, C., Kang, H., Hashemi, A., Chen, D., Diwakar, M., Haufe, S., ... &
    Nagarajan, S. S. (2023). Bayesian algorithms for joint estimation of brain
    activity and noise in electromagnetic imaging. IEEE Transactions on Medical
    Imaging.
    """

    learned_noise_cov: np.ndarray

    meta = SolverMeta(
        acronym="Champagne",
        full_name="Champagne (Sparse Bayesian Learning)",
        category="Bayesian",
        description=(
            "Sparse Bayesian learning method for M/EEG/EEG source imaging using "
            "Type-II maximum likelihood / evidence maximization updates. Supports "
            "multiple update rules and optional noise learning variants."
        ),
        references=[
            "Hashemi et al. (2021). Unification of sparse Bayesian learning algorithms for electromagnetic brain imaging with the majorization minimization framework. NeuroImage 239, 118309.",
            "Hashemi et al. Joint Learning of Full-structure Noise in Hierarchical Bayesian Regression Models. IEEE Transactions on Medical Imaging. PMC11957911.",
            "Wipf, D., & Nagarajan, S. (2009). A unified Bayesian framework for MEG/EEG source imaging. NeuroImage, 44(3), 947–966.",
            "Owen, J. P., Wipf, D. P., Attias, H. T., Sekihara, K., & Nagarajan, S. S. (2012). Performance evaluation of the Champagne source reconstruction algorithm on simulated and real M/EEG data. NeuroImage, 60(1), 305–323.",
            "Cai, C., Kang, H., Hashemi, A., Chen, D., Diwakar, M., Haufe, S., Sekihara, K., Wu, W., & Nagarajan, S. S. (2023). Bayesian algorithms for joint estimation of brain activity and noise in electromagnetic imaging. IEEE Transactions on Medical Imaging, 42(3), 762–773.",
        ],
    )

    def __init__(
        self,
        name="Champagne",
        update_rule=None,
        beta_init=0.5,
        beta_lr=0.01,
        theta=0.01,
        noise_learning="fixed",
        noise_learning_mode="fixed",
        rank_tol: float = 1e-12,
        eps: float = 1e-15,
        **kwargs,
    ):
        """
        Parameters
        ----------
        update_rule : str or None
            Defaults to Convexity for the FUN and NLChampagne shortcuts,
            and MacKay otherwise. Available rules include "MacKay", "Convexity", "MM", "LowSNR", "EM", "AR-EM", "TEM"
        beta_init : float
            Initial AR(1) coefficient for AR-EM update rule (default: 0.5)
        beta_lr : float
            Learning rate for beta optimization in AR-EM (default: 0.01)
        theta : float
            Regularization parameter for TEM update rule (default: 0.01)
        noise_learning : str
            Noise learning strategy: "fixed", "learn", "FUN", "HSChampagne", "NLChampagne"
            - "fixed": Use provided noise covariance (standard Champagne)
            - "learn": Learn noise with specified mode
            - "FUN": Alias for noise_learning_mode="full"
            - "HSChampagne": Alias for noise_learning_mode="homoscedastic"
            - "NLChampagne": Alias for noise_learning_mode="precision"
        noise_learning_mode : str
            How to parameterize learned noise: "diagonal", "homoscedastic", "full", "precision"
            - "homoscedastic": Learn one scalar variance by MM
            - "diagonal": Learn diagonal elements independently (like NLChampagne diagonal mode)
            - "full": Learn a full covariance using the FUN geometric mean
            - "precision": Alias for diagonal noise learning
        """
        if update_rule is None:
            update_rule = (
                "Convexity"
                if noise_learning.lower() in {"fun", "nlchampagne"}
                else "MacKay"
            )
        self.name = update_rule + " " + name
        self.update_rule = update_rule
        self.beta_init = beta_init
        self.beta_lr = beta_lr
        self.theta = theta
        self.rank_tol = float(rank_tol)
        self.eps = float(eps)

        # Handle noise learning aliases
        if noise_learning.lower() == "fun":
            self.noise_learning = "learn"
            self.noise_learning_mode = "full"
        elif noise_learning.lower() == "hschampagne":
            self.noise_learning = "learn"
            self.noise_learning_mode = "homoscedastic"
        elif noise_learning.lower() == "nlchampagne":
            self.noise_learning = "learn"
            self.noise_learning_mode = "precision"
        else:
            self.noise_learning = noise_learning
            self.noise_learning_mode = noise_learning_mode

        if self.noise_learning == "learn":
            self.name = f"{update_rule} Champagne ({self.noise_learning_mode} noise)"

        return super().__init__(**kwargs)

    def make_inverse_operator(
        self,
        forward,
        mne_obj=None,
        *args,
        alpha="auto",
        max_iter=2000,
        noise_cov: mne.Covariance | None = None,
        prune=True,
        pruning_thresh=1e-3,
        convergence_criterion=1e-8,
        **kwargs,
    ):
        """Calculate inverse operator.

        Parameters
        ----------
        forward : mne.Forward
            The mne-python Forward model instance.
        mne_obj : [mne.Evoked, mne.Epochs, mne.io.Raw]
            The MNE data object.

        alpha : float
            The regularization parameter.
        max_iter : int
            Maximum number of iterations.
        noise_cov : [None, mne.Covariance]
            The noise covariance matrix. Use "None" if not available.
        prune : bool
            If True, the algorithm sets small-activity dipoles to zero
            (pruning).
        pruning_thresh : float
            The threshold at which small gammas (dipole candidates) are set to
            zero.
        convergence_criterion : float
            Relative loss tolerance, or relative squared posterior change for LowSNR.

        Return
        ------
        self : object returns itself for convenience

        """
        super().make_inverse_operator(
            forward, mne_obj, *args, alpha=alpha, noise_cov=noise_cov, **kwargs
        )

        n_chans = self.leadfield.shape[0]
        supplied_noise = noise_cov is not None
        if noise_cov is None:
            noise_cov = self.make_identity_noise_cov(list(self.forward.ch_names))
        noise_cov, noise_cov_ch_names = self.coerce_noise_cov(noise_cov)
        forward_ch_names = list(self.forward.ch_names)
        if noise_cov_ch_names != forward_ch_names:
            noise_cov = self.reorder_covariance_to_channels(
                noise_cov, noise_cov_ch_names, forward_ch_names
            )
        if noise_cov.shape != (n_chans, n_chans):
            msg = (
                f"noise_cov has shape {noise_cov.shape}, expected {(n_chans, n_chans)}"
            )
            raise ValueError(msg)
        noise_cov = 0.5 * (noise_cov + noise_cov.T)

        # SSP projection via standard pipeline (no whitening — Champagne
        # handles noise_cov internally in its EM updates).
        wf = self.prepare_whitened_forward(None)
        self._sensor_projector = wf.projector

        self.max_iter = max_iter
        self.prune = prune
        self.pruning_thresh = pruning_thresh
        self.convergence_criterion = convergence_criterion
        self.alpha_scaler = 1.0

        data = self.unpack_data_obj(mne_obj)
        # A projected-out direction carries no noise observations. Inverting
        # it destabilizes full covariance learning. Keep diagonal learning
        # in physical sensor axes because diagonality depends on the basis.
        transform = wf.sensor_transform
        gain = wf.G_white
        basis = None
        if wf.n_eff < n_chans and (
            self.noise_learning_mode in {"homoscedastic", "full"}
            or (self.noise_learning == "fixed" and self.update_rule.lower() == "lowsnr")
        ):
            values, vectors = np.linalg.eigh(wf.projector)
            basis = vectors[:, values > 0.5]
            transform = basis.T @ transform
            gain = basis.T @ gain
        data_projected = transform @ np.asarray(data, dtype=float)
        noise_cov_projected = transform @ noise_cov @ transform.T
        noise_cov_projected = 0.5 * (noise_cov_projected + noise_cov_projected.T)
        # Use a normalized shape matrix so alpha controls the noise scale.
        # This keeps noise_cov = alpha * shape_cov dimensionally coherent when
        # alpha is scaled from data covariance.
        noise_eigs = np.linalg.svd(noise_cov_projected, compute_uv=False)
        noise_scale = float(np.max(noise_eigs)) if noise_eigs.size else 1.0
        if not np.isfinite(noise_scale) or noise_scale <= 0:
            noise_scale = 1.0
        self.noise_cov_scale = noise_scale
        self.noise_cov_raw = noise_cov_projected
        self.noise_cov = noise_cov_projected / noise_scale

        data_cov = self.data_covariance(data_projected, center=True, ddof=1)
        # Initialize unit-column source variance from the average squared
        # matched-filter response. Work in those units so variance floors
        # and convergence do not depend on the recording amplitude.
        source_scale = 1.0
        if self.noise_learning == "learn" or self.update_rule.lower() == "lowsnr":
            norms = np.maximum(np.linalg.norm(gain, axis=0), self.eps)
            unit_gain = gain / norms
            moment = data_projected @ data_projected.T / data_projected.shape[1]
            matched_power = np.sum(unit_gain * (moment @ unit_gain), axis=0)
            source_scale = float(np.sqrt(max(float(np.mean(matched_power)), 0.0)))
            if not np.isfinite(source_scale) or source_scale <= 0:
                raise ValueError("Champagne requires a nonzero projected signal")
            if not supplied_noise:
                noise_scale = float(np.mean(data_projected**2))

        # Use the supplied noise scale as a single initialization.
        if self.noise_learning == "learn" and self.alpha == "auto":
            self.alphas = [float(noise_scale)]
        else:
            self.get_alphas(reference=data_cov)
        fit_data = data_projected / source_scale
        inverse_operators = []
        original_leadfield = self.leadfield
        self.leadfield = gain
        try:
            for alpha in self.alphas:
                inverse_operator_projected = self.make_champagne(
                    fit_data,
                    float(alpha) * float(self.alpha_scaler) / source_scale**2,
                    pruning_thresh=pruning_thresh,
                )
                if self.noise_learning == "learn":
                    self.learned_noise_cov *= source_scale**2
                    if basis is not None:
                        self.learned_noise_cov = (
                            basis @ self.learned_noise_cov @ basis.T
                        )
                inverse_operators.append(inverse_operator_projected @ transform)
        finally:
            self.leadfield = original_leadfield

        self.inverse_operators = [
            InverseOperator(inverse_operator, self.name)
            for inverse_operator in inverse_operators
        ]
        return self

    def make_champagne(self, Y, alpha, pruning_thresh=1e-3):
        """Majorization-Minimization Champagne method.

        Parameters
        ----------
        Y : array, shape (n_sensors,)
            measurement vector, capturing sensor measurements
        alpha : float
            The regularization parameter.

        Returns
        -------
        x : numpy.ndarray
            Parameter vector, e.g., source vector in the context of BSI (x in the cost
            function formula).
        """
        n_chans, n_dipoles = self.leadfield.shape
        _, n_times = Y.shape
        L_orig = np.asarray(self.leadfield, dtype=float)
        L_norms = np.maximum(np.linalg.norm(L_orig, axis=0), self.eps)
        L_full_scaled = L_orig / L_norms
        L = L_full_scaled.copy()

        # Data and gain already share the same sensor projection. Subtracting
        # only the data's channel mean changes the likelihood.
        Y_scaled = np.asarray(Y, dtype=float)
        if self.noise_learning == "learn":
            power = float(np.mean(Y_scaled**2)) if Y_scaled.size else 0.0
            if not np.isfinite(power) or power <= 0:
                raise ValueError("Noise learning requires finite nonzero data")
            # A moment can lose rank for short or projected recordings.
            noise_floor = np.finfo(float).eps * n_chans * power

        gammas = np.ones(n_dipoles)

        # Initialize noise covariance based on learning mode
        I_chans = np.eye(n_chans)
        base_noise_cov = getattr(self, "noise_cov", None)
        if base_noise_cov is None:
            base_noise_cov = I_chans
        base_noise_cov = np.asarray(base_noise_cov, dtype=float)
        if base_noise_cov.shape != (n_chans, n_chans):
            base_noise_cov = I_chans
        base_noise_cov = 0.5 * (base_noise_cov + base_noise_cov.T)

        if self.noise_learning == "learn":
            if self.noise_learning_mode in {"diagonal", "precision"}:
                base_noise_cov = np.diag(np.diag(base_noise_cov))
            elif self.noise_learning_mode == "homoscedastic":
                base_noise_cov = I_chans
            elif self.noise_learning_mode == "fixed":
                raise ValueError(
                    "Specify a learned noise mode when noise_learning is learn"
                )
        noise_cov = float(alpha) * base_noise_cov
        if self.noise_learning == "learn":
            minimum = np.linalg.eigvalsh(noise_cov)[0]
            if minimum < noise_floor:
                noise_cov = noise_cov + (noise_floor - minimum) * I_chans

        # Fast path: delegate to shared SBL engine for standard rules
        rule_lower = self.update_rule.lower()
        _fast_rules = {
            "mackay",
            "convexity",
            "mm",
            "em",
            "adaptive",
            "dynamic_adaptive",
        }
        if rule_lower in _fast_rules and self.noise_learning != "learn":
            sbl_rule: str | GammaUpdateRule
            if rule_lower == "adaptive":
                noise_diag_mean = float(np.mean(np.diag(noise_cov)))

                def adaptive_rule(mu_x, gammas, z_diag, n_times, _ndm=noise_diag_mean):
                    upper = np.mean(mu_x**2, axis=1)
                    snr = upper / _ndm
                    exp = 0.5 + 0.5 / (1 + np.exp(-snr + 5))
                    return (upper / (z_diag + 1e-20)) ** exp

                sbl_rule = adaptive_rule
            elif rule_lower == "dynamic_adaptive":
                noise_diag_mean = float(np.mean(np.diag(noise_cov)))
                _iter_count = [0]

                def dynamic_rule(
                    mu_x, gammas, z_diag, n_times, _ndm=noise_diag_mean, _it=_iter_count
                ):
                    upper = np.mean(mu_x**2, axis=1)
                    snr = upper / _ndm
                    i = _it[0]
                    _it[0] += 1
                    ifact = 1 - np.exp(-i / 10)
                    sfact = 1 / (1 + np.exp(-snr + 5))
                    mackay = upper / (gammas * z_diag + 1e-20)
                    convex = np.sqrt(upper / (z_diag + 1e-20))
                    weighted = (sfact * mackay + (1 - sfact) * convex) ** ifact
                    smooth = 0.1 * (1 - ifact)
                    return (1 - smooth) * weighted + smooth * gammas

                sbl_rule = dynamic_rule
            else:
                sbl_rule = rule_lower
            result = sbl_iterate(
                L=L_full_scaled,
                Y=Y_scaled,
                noise_cov=noise_cov,
                update_rule=sbl_rule,
                inverse_fn=_sensor_precision,
                max_iter=self.max_iter,
                prune=self.prune,
                pruning_thresh=pruning_thresh,
                conv_crit=self.convergence_criterion,
            )
            gammas_scaled = np.zeros(n_dipoles)
            gammas_scaled[result.active_set] = result.gammas
            gammas_final = gammas_scaled / (L_norms**2)
            Sigma_y_final = noise_cov + (L_orig * gammas_final) @ L_orig.T
            Sigma_y_final = 0.5 * (Sigma_y_final + Sigma_y_final.T)
            Sigma_y_final_inv = _sensor_precision(Sigma_y_final)
            return (Sigma_y_final_inv @ L_orig).T * gammas_final[:, None]

        # Explicit iteration for LowSNR, temporal rules and noise learning.
        # Vectorized initial posterior
        Sigma_y = noise_cov + (L * gammas) @ L.T
        Sigma_y = 0.5 * (Sigma_y + Sigma_y.T)
        Sigma_y_inv = _sensor_precision(Sigma_y)
        SiL = Sigma_y_inv @ L
        mu_x = (SiL.T @ Y_scaled) * gammas[:, None]

        loss_list = []
        active_set = np.arange(n_dipoles)

        # Initialize AR-EM specific variables if needed
        if rule_lower == "ar-em":
            beta = np.clip(self.beta_init, 0, 0.99)

            def make_ar1_covariance(beta, n_times):
                if beta == 0:
                    return np.identity(n_times)
                indices = np.arange(n_times)
                B = beta ** np.abs(indices[:, None] - indices[None, :])
                B = B / (1 - beta**2)
                return B

            B = make_ar1_covariance(beta, n_times)

        # Initialize TEM specific variables if needed
        if rule_lower == "tem":
            It = np.identity(n_times)
            mu_x_scaled_init = mu_x / (gammas[:, np.newaxis] + 1e-10)
            B_hat = mu_x_scaled_init.T @ mu_x + self.theta * It
            B = B_hat / self._frob(B_hat)

        fixed_gain_power = None
        if rule_lower == "lowsnr" and self.noise_learning != "learn":
            fixed_gain_power = self._whitened_gain_power(L, noise_cov)

        for i_iter in range(self.max_iter):
            old_gammas = gammas.copy()
            previous_mean = mu_x

            # Compute both updates before changing or pruning any source.
            if self.noise_learning == "learn":
                residuals_old = Y_scaled - L @ mu_x
                noise_cov_next = self._update_noise_covariance_pruned(
                    residuals_old, L, gammas, Sigma_y_inv, noise_cov, n_times
                )

            # SiL cached from posterior recompute (or initial)
            z_diag = np.sum(L * SiL, axis=0)

            if rule_lower == "em":
                diag_Sigma_x = gammas - gammas**2 * z_diag
                gammas = diag_Sigma_x + np.mean(mu_x**2, axis=1)

            elif rule_lower == "mackay":
                upper_term = np.mean(mu_x**2, axis=1)
                gammas = upper_term / (gammas * z_diag + 1e-20)

            elif rule_lower == "lowsnr":
                gain_power = (
                    fixed_gain_power[active_set]
                    if fixed_gain_power is not None
                    else self._whitened_gain_power(L, noise_cov)
                )
                gammas = np.sqrt(
                    np.divide(
                        np.mean(mu_x**2, axis=1),
                        gain_power,
                        out=np.zeros_like(gain_power),
                        where=gain_power > 0,
                    )
                )

            elif rule_lower in {"convexity", "mm"}:
                upper_term = np.mean(mu_x**2, axis=1)
                gammas = np.sqrt(upper_term / (z_diag + 1e-20))

            elif rule_lower == "ar-em":
                diag_Sigma_x = gammas - gammas**2 * z_diag

                try:
                    B_inv = np.linalg.inv(B)
                except np.linalg.LinAlgError:
                    B_inv = np.linalg.pinv(B)

                mu_x_B_inv = mu_x @ B_inv
                mahalanobis_terms = np.sum(mu_x * mu_x_B_inv, axis=1)
                gammas = diag_Sigma_x + mahalanobis_terms

                active_mask = gammas > self.pruning_thresh
                if np.any(active_mask):
                    mu_x_active = mu_x[active_mask]
                    autocorr_sum = np.sum(mu_x_active[:, :-1] * mu_x_active[:, 1:])
                    norm_sum = np.sum(mu_x_active[:, :-1] ** 2)

                    if norm_sum > 1e-10:
                        beta_gradient = autocorr_sum / norm_sum
                        beta = beta + self.beta_lr * (beta_gradient - beta)
                        beta = np.clip(beta, 0, 0.99)
                        B = make_ar1_covariance(beta, n_times)

            elif rule_lower == "tem":
                diag_Sigma_x = gammas - gammas**2 * z_diag

                try:
                    B_inv = np.linalg.inv(B)
                except np.linalg.LinAlgError:
                    B_inv = np.linalg.pinv(B)

                mu_x_B_inv = mu_x @ B_inv
                mahalanobis_terms = np.sum(mu_x * mu_x_B_inv, axis=1)
                gammas = diag_Sigma_x + mahalanobis_terms

                mu_x_scaled_t = mu_x / (gammas[:, np.newaxis] + 1e-10)
                B_hat = mu_x_scaled_t.T @ mu_x + self.theta * It
                B = B_hat / self._frob(B_hat)

            elif rule_lower == "adaptive":
                upper_term = np.mean(mu_x**2, axis=1)
                snr_estimate = upper_term / np.mean(np.diag(noise_cov))
                adaptive_exponent = 0.5 + 0.5 / (1 + np.exp(-snr_estimate + 5))
                gammas = (upper_term / z_diag) ** adaptive_exponent

            elif rule_lower == "dynamic_adaptive":
                upper_term = np.mean(mu_x**2, axis=1)
                snr_estimate = upper_term / np.mean(np.diag(noise_cov))
                iteration_factor = 1 - np.exp(-i_iter / 10)
                snr_factor = 1 / (1 + np.exp(-snr_estimate + 5))
                mackay_update = upper_term / (gammas * z_diag + 1e-20)
                convexity_update = np.sqrt(upper_term / (z_diag + 1e-20))
                weighted_update = (
                    snr_factor * mackay_update + (1 - snr_factor) * convexity_update
                ) ** iteration_factor
                smoothing_factor = 0.1 * (1 - iteration_factor)
                gammas = (
                    1 - smoothing_factor
                ) * weighted_update + smoothing_factor * gammas

            # Remove nans
            gammas[np.isnan(gammas)] = 0

            # Stop if gammas went to zero
            if np.linalg.norm(gammas) == 0:
                gammas = old_gammas
                break

            if self.prune:
                active_set_idc = np.where(gammas > (pruning_thresh * gammas.max()))[0]

                if len(active_set_idc) == 0:
                    gammas = old_gammas
                    break
                active_set = active_set[active_set_idc]
                gammas = gammas[active_set_idc]
                L = L[:, active_set_idc]

            if self.noise_learning == "learn":
                noise_cov = noise_cov_next
                if self.noise_learning_mode == "full":
                    minimum = np.linalg.eigvalsh(noise_cov)[0]
                    if minimum < noise_floor:
                        noise_cov = noise_cov + (noise_floor - minimum) * I_chans
                else:
                    noise_cov = np.diag(np.maximum(np.diag(noise_cov), noise_floor))

            # Recompute posterior with Cholesky
            Sigma_y = noise_cov + (L * gammas) @ L.T
            Sigma_y = 0.5 * (Sigma_y + Sigma_y.T)
            Sigma_y_inv = _sensor_precision(Sigma_y)
            SiL = Sigma_y_inv @ L
            mu_x = (SiL.T @ Y_scaled) * gammas[:, None]

            if rule_lower == "lowsnr":
                # Algorithm 1 monitors posterior change. A pruning step
                # changes the support, so compare only on a stable set.
                if previous_mean.shape == mu_x.shape:
                    change = np.sum((mu_x - previous_mean) ** 2)
                    if change <= self.convergence_criterion * np.sum(previous_mean**2):
                        break
                continue

            # Negative log-marginal-likelihood
            data_fit = np.trace(Sigma_y_inv @ Y_scaled @ Y_scaled.T) / n_times
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                sign, log_det = np.linalg.slogdet(Sigma_y)
            if sign <= 0 or not np.isfinite(log_det):
                log_det = np.finfo(float).max / 2
            loss = data_fit + log_det

            loss_list.append(loss)

            if len(loss_list) > 1:
                relative_change = (loss_list[-2] - loss) / max(
                    abs(loss_list[-2]), np.finfo(float).tiny
                )

                if self.verbose > 1:
                    logger.debug(
                        f"Iteration {i_iter}: loss = {loss:.6f}, relative change = {relative_change:.6f}, Active set size = {len(active_set)}"
                    )

                if relative_change > 0 and relative_change < self.convergence_criterion:
                    if self.verbose > 0:
                        logger.info(
                            f"Converged because {relative_change:.6f} < {self.convergence_criterion:.6f}"
                        )
                    break
            else:
                if self.verbose > 1:
                    logger.debug(
                        f"Iteration {i_iter}: loss = {loss:.6f}, Active set size = {len(active_set)}"
                    )

        # Final inverse operator construction in original source units.
        gammas_scaled = np.zeros(n_dipoles)
        gammas_scaled[active_set] = gammas
        gammas_final = gammas_scaled / (L_norms**2)

        noise_cov_final = noise_cov

        Sigma_y = noise_cov_final + (L_orig * gammas_final) @ L_orig.T
        Sigma_y = 0.5 * (Sigma_y + Sigma_y.T)
        Sigma_y_inv = _sensor_precision(Sigma_y)
        inverse_operator = (Sigma_y_inv @ L_orig).T * gammas_final[:, None]

        # Store learned noise covariance
        if self.noise_learning == "learn":
            self.learned_noise_cov = noise_cov_final
            if self.verbose > 0:
                if self.noise_learning_mode == "homoscedastic":
                    logger.info(f"Learned noise variance: {noise_cov_final[0, 0]:.6f}")
                elif self.noise_learning_mode == "diagonal":
                    logger.info(
                        f"Learned noise variance range: [{np.diag(noise_cov_final).min():.6f}, {np.diag(noise_cov_final).max():.6f}]"
                    )

        # Store learned beta for AR-EM
        if self.update_rule.lower() == "ar-em":
            self.learned_beta = beta
            if self.verbose > 0:
                logger.info(f"Learned AR(1) coefficient: {beta:.4f}")

        # This is how the final source estimate could be calculated:
        # mu_x = inverse_operator @ Y

        return inverse_operator

    def _whitened_gain_power(self, gain, noise):
        """Column powers for the first-order low-SNR log-det expansion."""
        values, vectors = np.linalg.eigh(noise)
        keep = values > self.rank_tol * values.max()
        if not np.any(keep):
            raise ValueError("LowSNR needs positive noise power")
        whitened = (vectors[:, keep].T @ gain) / np.sqrt(values[keep, None])
        return np.sum(whitened**2, axis=0)

    @staticmethod
    def _frob(x):
        """Frobenius norm helper for TEM update rule"""
        if len(x.shape) == 1:
            x = x[:, np.newaxis]
        return np.sqrt(np.trace(x @ x.T))

    def _update_noise_covariance_pruned(
        self,
        residuals,
        L_act,
        gammas,
        Sigma_y_inv,
        current_noise_cov,
        n_times,
    ):
        """Minimize the noise MM bound using the current posterior.

        For residual moment M and total sensor precision C the bound is
        tr(C N) + tr(M inv(N)). Restrict N before minimizing to obtain
        the scalar and diagonal cases. The full optimum solves N C N = M.
        """
        if self.noise_learning_mode == "homoscedastic":
            variance = np.sqrt(np.sum(residuals**2) / (n_times * np.trace(Sigma_y_inv)))
            return np.eye(L_act.shape[0]) * variance
        if self.noise_learning_mode == "full":
            moment = (residuals @ residuals.T) / n_times
            return self._fun_learning_cov_est(
                Sigma_y_inv, moment, update_mode="geodesic"
            )
        if self.noise_learning_mode in {"diagonal", "precision"}:
            return np.diag(
                np.sqrt(np.mean(residuals**2, axis=1) / np.diag(Sigma_y_inv))
            )
        raise ValueError(f"Unknown learned noise mode: {self.noise_learning_mode!r}")

    @staticmethod
    def _fun_learning_cov_est(C, M, update_mode="diagonal"):
        """FUN covariance learning update.

        Parameters
        ----------
        C : array, shape (n, n)
            Precision matrix (inverse covariance)
        M : array, shape (n, n)
            Sample covariance matrix
        update_mode : str
            Either "diagonal" or "geodesic"

        Returns
        -------
        S : array, shape (n, n)
            Updated covariance estimate
        """
        if update_mode == "diagonal":
            # Simple diagonal update
            h = np.diag(C)
            g = np.diag(M)
            p = np.sqrt(g / h)
            S = np.diag(p)

        elif update_mode == "geodesic":
            # Solve S C S = M for SPD precision C and PSD residual moment M.
            C = 0.5 * (C + C.T)
            eigenvals, eigenvecs = np.linalg.eigh(C)
            floor = np.finfo(float).eps * max(
                float(eigenvals.max()), np.finfo(float).tiny
            )
            root = np.sqrt(np.maximum(eigenvals, floor))
            sqrt_C = (eigenvecs * root) @ eigenvecs.T
            inv_sqrt_C = (eigenvecs / root) @ eigenvecs.T
            inner = sqrt_C @ (0.5 * (M + M.T)) @ sqrt_C
            inner_vals, inner_vecs = np.linalg.eigh(0.5 * (inner + inner.T))
            inner_sqrt = (
                inner_vecs * np.sqrt(np.maximum(inner_vals, 0.0))
            ) @ inner_vecs.T
            S = inv_sqrt_C @ inner_sqrt @ inv_sqrt_C
            S = 0.5 * (S + S.T)

        else:
            raise ValueError(
                f"update_mode {update_mode} unknown. Use 'diagonal' or 'geodesic'."
            )

        return np.real(S)
