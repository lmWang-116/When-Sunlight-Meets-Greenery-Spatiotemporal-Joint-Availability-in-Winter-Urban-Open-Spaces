# Global full shared cohort; identical weighted fitting engine to cluster models.










# =========================================================
# 0. Packages
# =========================================================

packages <- c(
  "readr",
  "dplyr",
  "tidyr",
  "ggplot2",
  "xgboost",
  "mgcv",
  "patchwork", "terra", "doParallel", "foreach"
)

new_packages <- packages[!(packages %in% installed.packages()[, "Package"])]
if (length(new_packages) > 0) {
  install.packages(new_packages, repos="http")
}

library(readr)
library(dplyr)
library(tidyr)
library(ggplot2)
library(xgboost)
library(mgcv)
library(patchwork)
library(doParallel)  
library(foreach)     


# =========================================================
# 0.1 Font and figure-save helpers
# =========================================================

setup_plot_font <- function(preferred_family = "Arial") {
  # On Windows, explicitly register Arial for base/grid graphics.
  # This avoids the common grid graphics error when saving ggplot figures.
  if (.Platform$OS.type == "windows") {
    try(
      grDevices::windowsFonts(Arial = grDevices::windowsFont("Arial")),
      silent = TRUE
    )
  }
  preferred_family
}

FONT_FAMILY <- setup_plot_font("Arial")

save_ggplot <- function(plot, filename, width, height, dpi = 300) {
  ext <- tolower(tools::file_ext(filename))
  
  if (ext == "png") {
    if (requireNamespace("ragg", quietly = TRUE)) {
      ggplot2::ggsave(
        filename = filename,
        plot = plot,
        width = width,
        height = height,
        dpi = dpi,
        device = ragg::agg_png,
        bg = "white"
      )
    } else if (isTRUE(capabilities("cairo"))) {
      ggplot2::ggsave(
        filename = filename,
        plot = plot,
        width = width,
        height = height,
        dpi = dpi,
        device = "png",
        type = "cairo",
        family = FONT_FAMILY,
        bg = "white"
      )
    } else {
      ggplot2::ggsave(
        filename = filename,
        plot = plot,
        width = width,
        height = height,
        dpi = dpi,
        bg = "white"
      )
    }
  } else if (ext == "pdf") {
    if (isTRUE(capabilities("cairo"))) {
      ggplot2::ggsave(
        filename = filename,
        plot = plot,
        width = width,
        height = height,
        device = grDevices::cairo_pdf,
        family = FONT_FAMILY,
        bg = "white"
      )
    } else {
      # Fallback. On most Windows/RStudio installations cairo is available.
      ggplot2::ggsave(
        filename = filename,
        plot = plot,
        width = width,
        height = height,
        device = "pdf",
        family = FONT_FAMILY,
        bg = "white"
      )
    }
  } else {
    ggplot2::ggsave(
      filename = filename,
      plot = plot,
      width = width,
      height = height,
      dpi = dpi,
      bg = "white"
    )
  }
}


# =========================================================
# 1. Paths
# =========================================================



RESPONSE_PATHS <- c(
  S = "",
  G = "",
  C_multiply="",
  D_z=""
  )
# D_z uses the precomputed mismatch mean, not class residuals.
CLASS_CODES <- c(1,2,3,4,5,6,8,11,13) 
MIN_RESPONSE_COVERAGE <- 0  
PREPARE_ONLY <- FALSE       
BLOCK_SIZES <- c(200,400,600)
# BLOCK_M <- 200
out_dir <- file.path("")
dir.create(out_dir,recursive=TRUE,showWarnings=FALSE)
terra::terraOptions(tempdir=out_dir,memfrac=0.5,progress=1)
# =========================================================
# 2. Settings
# =========================================================

RESPONSES <- names(RESPONSE_PATHS)


SEED_BASE <- 42

N_REPEATS <- 10

TRAIN_FRAC <- 0.8
CV_FOLDS <- 5

RUN_TAG <- paste0(N_REPEATS, "runs")

# Native xgboost parallel threads.
XGB_NTHREAD <- 1L
n_cores <- min(5, N_REPEATS)

# Plot settings
FIG_WIDTH <- 10

IMPORTANCE_TOP_N <- 20

# For dependence plots, only draw the central predictor range.
# Only the displayed SHAP predictor range is trimmed; model samples are unchanged.
PLOT_Q_LOW <- 0.005
PLOT_Q_HIGH <- 0.995

SHAP_SMOOTH_K <- 10
SHAP_GRID_N <- 50

SHAP_POINT_ALPHA <- 0.25
SHAP_POINT_SIZE <- 0.3

# Color settings
RESPONSE_COLORS <- c(S="#2C7FB8",G="#2C7FB8", C_multiply="#2C7FB8", D_z="#2C7FB8") 

COL_SHAP_LINE <- "#CC2200"
COL_SHAP_CI <- "#FF6699"
COL_SHAP_PI <- "#FFAAAA"
COL_SHAP_POINT <- "#2C7FB8"

COL_GRID <- "#E6E6E6"
COL_AXIS <- "#333333"

candidate_vars_base <- c("building_cover","building_h_mean","canopy_h_mean","evergreen_cover",
                         "deciduous_cover","adb_m",
                         "adt_m")






# =========================================================
# 3. XGBoost hyperparameter grid
# =========================================================

xgb_tune_grid <- expand.grid(
  nrounds = c(1200),
  max_depth = c(4,8,12),
  eta = c(0.02, 0.05),
  gamma = c(0.02, 0.05),
  colsample_bytree = c(0.9,1),
  min_child_weight = c(5,10),
  subsample = c(0.8)
)

write_csv(
  xgb_tune_grid,
  file.path(out_dir, "XGBoost_tuning_grid.csv")
)

# =========================================================
# 4. Helper functions: general
# =========================================================

get_response_color <- function(response_name) {
  if (!response_name %in% names(RESPONSE_COLORS)) stop("Unknown response:", response_name)
  unname(RESPONSE_COLORS[[response_name]])
}

theme_paper <- function(base_size = 10) {
  theme_bw(base_size = base_size, base_family = FONT_FAMILY) +
    theme(
      text = element_text(family = FONT_FAMILY, color = COL_AXIS),
      panel.grid.major = element_line(color = COL_GRID, linewidth = 0.25),
      panel.grid.minor = element_blank(),
      panel.border = element_rect(color = "black", fill = NA, linewidth = 0.55),
      strip.background = element_blank(),
      strip.text = element_text(size = base_size, color = COL_AXIS),
      axis.title = element_text(size = base_size + 1, color = COL_AXIS),
      axis.text = element_text(size = base_size - 1, color = COL_AXIS),
      axis.ticks = element_line(color = "black", linewidth = 0.35),
      legend.title = element_text(size = base_size),
      legend.text = element_text(size = base_size - 1),
      plot.title = element_blank()
    )
}

make_numeric_matrix <- function(df, selected_vars) {
  
  out <- as.data.frame(df[, selected_vars, drop = FALSE])
  
  for (v in selected_vars) {
    out[[v]] <- as.numeric(out[[v]])
  }
  
  mat <- as.matrix(out)
  storage.mode(mat) <- "double"
  colnames(mat) <- selected_vars
  
  mat
}

make_dmatrix <- function(x_mat, y, weights=NULL) {
  xgb.DMatrix(
    data = x_mat,
    label = as.numeric(y),
    weight = weights,
    missing = NA
  )
}

# =========================================================
# 5. Helper functions: metrics and summaries
# =========================================================

calc_metrics <- function(obs, pred) {
  
  ok <- is.finite(obs) & is.finite(pred)
  
  obs <- obs[ok]
  pred <- pred[ok]
  
  if (length(obs) < 2) {
    return(data.frame(
      n = length(obs),
      r = NA_real_,
      R2 = NA_real_,
      rmse = NA_real_,
      mae = NA_real_
    ))
  }
  
  r_val <- cor(obs, pred, use = "complete.obs")
  
  sse <- sum((pred - obs)^2, na.rm = TRUE)
  sst <- sum((obs - mean(obs, na.rm = TRUE))^2, na.rm = TRUE)
  
  if (!is.finite(sst) || sst == 0) {
    R2_val <- NA_real_
  } else {
    R2_val <- 1 - sse / sst
  }
  
  data.frame(
    n = length(obs),
    r = r_val,
    R2 = R2_val,
    rmse = sqrt(mean((pred - obs)^2, na.rm = TRUE)),
    mae = mean(abs(pred - obs), na.rm = TRUE)
  )
}

summarise_mean_sd <- function(df, group_cols, value_cols) {
  
  out_list <- list()
  
  for (v in value_cols) {
    
    tmp <- df %>%
      group_by(across(all_of(group_cols))) %>%
      summarise(
        mean_value = mean(.data[[v]], na.rm = TRUE),
        sd_value = sd(.data[[v]], na.rm = TRUE),
        .groups = "drop"
      )
    
    names(tmp)[names(tmp) == "mean_value"] <- paste0(v, "_mean")
    names(tmp)[names(tmp) == "sd_value"] <- paste0(v, "_sd")
    
    out_list[[v]] <- tmp
  }
  
  Reduce(function(x, y) full_join(x, y, by = group_cols), out_list)
}

fill_gain_importance <- function(imp_raw, selected_vars, response_name, repeat_id) {
  
  if (is.null(imp_raw) || nrow(imp_raw) == 0) {
    imp_raw <- data.frame(
      Feature = character(0),
      Gain = numeric(0),
      Cover = numeric(0),
      Frequency = numeric(0)
    )
  } else {
    imp_raw <- as.data.frame(imp_raw)
  }
  
  data.frame(Feature = selected_vars) %>%
    left_join(imp_raw, by = "Feature") %>%
    mutate(
      Gain = replace_na(Gain, 0),
      Cover = replace_na(Cover, 0),
      Frequency = replace_na(Frequency, 0),
      response = response_name,
      repeat_id = repeat_id
    ) %>%
    select(response, repeat_id, Feature, Gain, Cover, Frequency)
}

# =========================================================
# 6. Helper functions: xgb.cv grid search
# =========================================================

extract_cv_best_metric <- function(cv_fit) {
  
  eval_log <- as.data.frame(cv_fit$evaluation_log)
  
  if (nrow(eval_log) == 0) {
    return(data.frame())
  }
  
  best_row <- which.min(eval_log$test_rmse_mean)
  last_row <- eval_log[best_row, , drop = FALSE]
  
  get_col <- function(patterns) {
    nm <- names(last_row)
    hit <- nm[Reduce(`|`, lapply(patterns, function(p) grepl(p, nm, ignore.case = TRUE)))]
    
    if (length(hit) == 0) {
      return(NA_real_)
    }
    
    as.numeric(last_row[[hit[1]]])
  }
  
  data.frame(
    iter = if ("iter" %in% names(last_row)) last_row$iter else nrow(eval_log),
    train_rmse_mean = get_col(c("^train.*rmse.*mean$", "^train_rmse_mean$")),
    train_rmse_sd = get_col(c("^train.*rmse.*std$", "^train.*rmse.*sd$", "^train_rmse_std$")),
    test_rmse_mean = get_col(c("^test.*rmse.*mean$", "^test_rmse_mean$")),
    test_rmse_sd = get_col(c("^test.*rmse.*std$", "^test.*rmse.*sd$", "^test_rmse_std$"))
  )
}

run_xgb_cv_grid <- function(
    dtrain,
    tune_grid,
    folds,
    response_name,
    repeat_id,
    repeat_seed,
    response_out_dir,
    xgb_engine_nthread = XGB_NTHREAD 
) {
  
  cv_rows <- list()
  
  for (i in seq_len(nrow(tune_grid))) {
    
    params_i <- list(
      booster = "gbtree",
      objective = "reg:squarederror",
      eval_metric = "rmse",
      max_depth = tune_grid$max_depth[i],
      eta = tune_grid$eta[i],
      gamma = tune_grid$gamma[i],
      colsample_bytree = tune_grid$colsample_bytree[i],
      min_child_weight = tune_grid$min_child_weight[i],
      subsample = tune_grid$subsample[i],
      lambda = 1, alpha = 0, nthread = xgb_engine_nthread
    )
    
    nrounds_i <- tune_grid$nrounds[i]
    
    cat(
      "  CV grid", i, "/", nrow(tune_grid),
      "| nrounds =", nrounds_i,
      "| depth =", params_i$max_depth,
      "| eta =", params_i$eta,
      "| gamma =", params_i$gamma,
      "| min_child_weight =", params_i$min_child_weight,
      "\n"
    )
    
    set.seed(repeat_seed + i)
    
    cv_fit <- tryCatch(
      xgb.cv(
        params = params_i,
        data = dtrain,
        nrounds = nrounds_i,
        folds = folds,
        metrics = "rmse",
        showsd = TRUE,
        stratified = FALSE,
        verbose = 0,
        print_every_n = 50,
        early_stopping_rounds = 30,
        maximize = FALSE
      ),
      error = function(e) {
        cat("    xgb.cv failed:", conditionMessage(e), "\n")
        NULL
      }
    )
    
    if (is.null(cv_fit)) {
      metric_i <- data.frame(
        iter = NA_integer_,
        train_rmse_mean = NA_real_,
        train_rmse_sd = NA_real_,
        test_rmse_mean = NA_real_,
        test_rmse_sd = NA_real_
      )
    } else {
      metric_i <- extract_cv_best_metric(cv_fit)
    }
    
    cv_rows[[i]] <- bind_cols(
      data.frame(
        response = response_name,
        repeat_id = repeat_id,
        seed = repeat_seed,
        grid_id = i
      ),
      tune_grid[i, , drop = FALSE],
      metric_i
    )
  }
  
  cv_results <- bind_rows(cv_rows)
  cv_results
}

select_best_tune <- function(cv_results) {
  
  best <- cv_results %>%
    filter(is.finite(test_rmse_mean)) %>%
    arrange(test_rmse_mean, test_rmse_sd, nrounds) %>%
    slice(1)
  
  if (nrow(best) == 0) {
    stop("All xgb.cv grid-search results failed. Please check input data or tuning grid.")
  }
  
  best
}

# =========================================================
# 7. Helper functions: plotting
# =========================================================

plot_importance_mean_sd <- function(
    importance_df,
    response_name,
    response_out_dir,
    value_mean,
    value_sd,
    file_prefix,
    y_lab,
    save_plot = TRUE
) {
  
  main_col <- get_response_color(response_name)
  
  plot_df0 <- importance_df %>%
    filter(is.finite(.data[[value_mean]])) %>%
    arrange(desc(.data[[value_mean]]))
  
  if (!(value_sd %in% names(plot_df0))) {
    plot_df0[[value_sd]] <- 0
  }
  
  plot_df0[[value_sd]][!is.finite(plot_df0[[value_sd]])] <- 0
  
  top_n_use <- min(IMPORTANCE_TOP_N, nrow(plot_df0))
  
  if (top_n_use == 0) {
    return(NULL)
  }
  
  plot_df <- plot_df0 %>%
    slice(seq_len(top_n_use)) %>%
    arrange(.data[[value_mean]]) %>%
    mutate(Feature = factor(Feature, levels = Feature))
  
  p <- ggplot(plot_df, aes(x = Feature, y = .data[[value_mean]])) +
    geom_col(
      fill = main_col,
      width = 0.72,
      alpha = 0.88
    ) +
    geom_errorbar(
      aes(
        ymin = pmax(0, .data[[value_mean]] - .data[[value_sd]]),
        ymax = .data[[value_mean]] + .data[[value_sd]]
      ),
      width = 0.18,
      linewidth = 0.40,
      color = "#4D4D4D"
    ) +
    coord_flip(clip = "off") +
    scale_y_continuous(expand = expansion(mult = c(0, 0.08))) +
    
    scale_x_discrete(expand = expansion(add = 0.05)) + 
    labs(
      x = NULL,
      y = y_lab
    ) +
    theme_paper(base_size = 10) +
    theme(
      panel.border = element_rect(color = "black", fill = NA, linewidth = 0.6),
      axis.ticks = element_line(color = "black", linewidth = 0.4),
      axis.ticks.length.y = grid::unit(1.5, "pt"),
      
      axis.text.y = element_text(
        color = COL_AXIS,
        hjust = 1,
        margin = margin(r = 1) 
      ),
      plot.margin = margin(t = 4, r = 6, b = 4, l = 2)
    )
  
  if (isTRUE(save_plot)) {
    save_ggplot(
      filename = file.path(response_out_dir, paste0(file_prefix, "_", response_name, ".png")),
      plot = p, width = FIG_WIDTH, height = 4.8, dpi = 300
    )
    save_ggplot(
      filename = file.path(response_out_dir, paste0(file_prefix, "_", response_name, ".pdf")),
      plot = p, width = FIG_WIDTH, height = 4.8
    )
  }
  
  p
}

make_shap_dependence_tables <- function(
    test_features,
    shap_values,
    response_name,
    shap_importance,
    sample_weights,
    smooth_k = 10,
    grid_n = 200,
    q_low = PLOT_Q_LOW,
    q_high = PLOT_Q_HIGH
) {
  
  top_features <- shap_importance %>%
    arrange(desc(mean_abs_SHAP)) %>%
    pull(Feature) %>%
    head(6)  
  
  raw_point_df <- bind_rows(lapply(top_features, function(v) {
    data.frame(
      response = response_name,
      variable = v,
      x_raw = test_features[[v]],
      shap = shap_values[[v]],
      area_weight = sample_weights
    )
  })) %>%
    filter(is.finite(x_raw), is.finite(shap))
  
  range_df <- bind_rows(lapply(top_features, function(v) {
    
    x_use <- raw_point_df %>%
      filter(variable == v) %>%
      pull(x_raw)
    
    x_use <- x_use[is.finite(x_use)]
    
    if (length(x_use) < 2) {
      return(data.frame())
    }
    
    x_min <- as.numeric(quantile(x_use, probs = q_low, na.rm = TRUE, names = FALSE))
    x_max <- as.numeric(quantile(x_use, probs = q_high, na.rm = TRUE, names = FALSE))
    
    if (!is.finite(x_min) || !is.finite(x_max) || x_min == x_max) {
      return(data.frame())
    }
    
    data.frame(
      response = response_name,
      variable = v,
      x_min_used = x_min,
      x_max_used = x_max,
      plot_q_low = q_low,
      plot_q_high = q_high
    )
  }))
  
  point_df <- raw_point_df %>%
    inner_join(range_df, by = c("response", "variable")) %>%
    filter(
      x_raw >= x_min_used,
      x_raw <= x_max_used
    )
  
  smooth_df <- bind_rows(lapply(top_features, function(v) {
    
    tmp <- point_df %>%
      filter(variable == v) %>%
      select(x_raw, shap, area_weight, x_min_used, x_max_used, plot_q_low, plot_q_high) %>%
      filter(is.finite(x_raw), is.finite(shap))
    
    if (nrow(tmp) < 50 || length(unique(tmp$x_raw)) < 10) {
      return(data.frame())
    }
    
    # Central predictor range, excluding sparse edge regions.
    x_min <- unique(tmp$x_min_used)[1]
    x_max <- unique(tmp$x_max_used)[1]
    
    if (!is.finite(x_min) || !is.finite(x_max) || x_min == x_max) {
      return(data.frame())
    }
    
    n_unique <- length(unique(tmp$x_raw))
    k_use <- min(smooth_k, n_unique - 1)
    
    if (n_unique < 10 || k_use < 3) {
      return(data.frame())
    }
    
    gam_smooth <- tryCatch(
      mgcv::gam(
        shap ~ s(x_raw, k = k_use),
        data = tmp,
        weights = area_weight/mean(area_weight),
        method = "REML"
      ),
      error = function(e) NULL
    )
    
    if (is.null(gam_smooth)) {
      return(data.frame())
    }
    
    x_grid <- seq(x_min, x_max, length.out = grid_n)
    newdata <- data.frame(x_raw = x_grid)
    
    pred <- predict(
      gam_smooth,
      newdata = newdata,
      se.fit = TRUE,
      unconditional = TRUE
    )
    
    fit <- as.numeric(pred$fit)
    se <- as.numeric(pred$se.fit)
    
    df_res <- df.residual(gam_smooth)
    
    if (!is.finite(df_res) || df_res <= 0) {
      sigma_hat <- sd(residuals(gam_smooth), na.rm = TRUE)
    } else {
      sigma_hat <- sqrt(sum((tmp$area_weight/mean(tmp$area_weight))*residuals(gam_smooth)^2, na.rm = TRUE) / df_res)
    }
    
    data.frame(
      response = response_name,
      variable = v,
      x_raw = x_grid,
      fit = fit,
      se_fit = se,
      ci_lower = fit - 1.96 * se,
      ci_upper = fit + 1.96 * se,
      pi_lower = fit - 1.96 * sqrt(se^2 + sigma_hat^2),
      pi_upper = fit + 1.96 * sqrt(se^2 + sigma_hat^2),
      smooth_k = k_use,
      n_used_for_smooth = nrow(tmp),
      x_min_used = x_min,
      x_max_used = x_max,
      plot_q_low = q_low,
      plot_q_high = q_high
    )
  }))
  
  list(
    point_df = point_df,
    smooth_df = smooth_df
  )
}

plot_shap_dependence <- function(point_df, smooth_df, response_name, response_out_dir) {
  
  if (nrow(point_df) == 0 || nrow(smooth_df) == 0) {
    return(NULL)
  }
  
  
  feature_levels <- unique(point_df$variable)
  
  
  point_df$variable <- factor(point_df$variable, levels = feature_levels)
  smooth_df$variable <- factor(smooth_df$variable, levels = feature_levels)
  
  p <- ggplot() +
    geom_ribbon(
      data = smooth_df,
      aes(x = x_raw, ymin = pi_lower, ymax = pi_upper, group = variable),
      fill = COL_SHAP_PI, alpha = 0.3
    ) +
    geom_ribbon(
      data = smooth_df,
      aes(x = x_raw, ymin = ci_lower, ymax = ci_upper, group = variable),
      fill = COL_SHAP_CI, alpha = 0.5
    ) +
    geom_point(
      data = point_df,
      aes(x = x_raw, y = shap),
      color = COL_SHAP_POINT, alpha = SHAP_POINT_ALPHA, size = SHAP_POINT_SIZE
    ) +
    geom_line(
      data = smooth_df,
      aes(x = x_raw, y = fit, group = variable),
      color = COL_SHAP_LINE, linewidth = 0.95
    ) +
    geom_hline(
      yintercept = 0, linetype = "dashed", linewidth = 0.38, color = "#666666"
    ) +
    
    facet_wrap(
      ~ variable, scales = "free", ncol = 3, strip.position = "bottom", drop = FALSE
    ) +
    scale_x_continuous(position = "bottom") +
    labs(x = NULL, y = "SHAP value") +
    theme_paper(base_size = 10) +
    theme(
      panel.border = element_rect(color = "black", fill = NA, linewidth = 0.6),
      axis.ticks = element_line(color = "black", linewidth = 0.4),
      axis.title.x = element_blank(),
      strip.placement = "outside",
      strip.background = element_blank(),
      strip.text.x.bottom = element_text(
        size = 10, color = COL_AXIS, margin = margin(t = 4, b = 2)
      )
    )
  
  p
}


combine_shap_dependence_importance <- function(
    shap_dependence_plot,
    shap_importance_plot,
    response_name,
    response_out_dir
) {
  
  if (is.null(shap_dependence_plot) || is.null(shap_importance_plot)) {
    return(NULL)
  }
  
  p_combined <- shap_importance_plot / shap_dependence_plot +
    plot_layout(
      ncol = 1,
      heights = c(4, 5.5)
    )
  
  save_ggplot(
    filename = file.path(
      response_out_dir,
      paste0("SHAP_dependence_testset_plus_xgb_importance_SHAP_mean_sd_", response_name, ".png")
    ),
    plot = p_combined,
    width = FIG_WIDTH,
    height = 9,
    dpi = 300
  )
  
  save_ggplot(
    filename = file.path(
      response_out_dir,
      paste0("SHAP_dependence_testset_plus_xgb_importance_SHAP_mean_sd_", response_name, ".pdf")
    ),
    plot = p_combined,
    width = FIG_WIDTH,
    height = 9
  )
  
  p_combined
}

plot_observed_vs_predicted <- function(obs, pred, response_name, response_out_dir) {
  
  main_col <- get_response_color(response_name)
  
  plot_df <- data.frame(
    observed = obs,
    predicted = pred
  ) %>%
    filter(is.finite(observed), is.finite(predicted))
  
  if (nrow(plot_df) == 0) {
    return(NULL)
  }
  
  if (response_name %in% c("S", "G", "C")) {
    axis_lim <- range(c(plot_df$observed, plot_df$predicted, 0, 1), na.rm = TRUE)
  } else {
    axis_lim <- range(c(plot_df$observed, plot_df$predicted), na.rm = TRUE)
  }
  
  pad <- diff(axis_lim) * 0.05
  axis_lim <- c(axis_lim[1] - pad, axis_lim[2] + pad)
  
  metrics_df <- calc_metrics(plot_df$observed, plot_df$predicted)
  
  label_text <- paste0(
    "r = ", sprintf("%.3f", metrics_df$r),
    "\nR² = ", sprintf("%.3f", metrics_df$R2),
    "\nRMSE = ", sprintf("%.3f", metrics_df$rmse)
  )
  
  p <- ggplot(plot_df, aes(x = observed, y = predicted)) +
    geom_point(
      color = main_col,
      alpha = 0.24,
      size = 0.55
    ) +
    geom_abline(
      intercept = 0,
      slope = 1,
      linetype = "dashed",
      linewidth = 0.65,
      color = "#C51B7D"
    ) +
    annotate(
      "text",
      x = axis_lim[1] + 0.05 * diff(axis_lim),
      y = axis_lim[2] - 0.05 * diff(axis_lim),
      label = label_text,
      hjust = 0,
      vjust = 1,
      size = 3.2,
      family = FONT_FAMILY,
      color = "#333333"
    ) +
    coord_equal(
      xlim = axis_lim,
      ylim = axis_lim
    ) +
    labs(
      x = paste0("Observed ", response_name),
      y = paste0("Predicted ", response_name)
    ) +
    theme_paper(base_size = 10)
  
  save_ggplot(
    filename = file.path(response_out_dir, paste0("observed_vs_predicted_testset_", response_name, ".png")),
    plot = p,
    width = FIG_WIDTH,
    height = 5.0,
    dpi = 300
  )
  
  save_ggplot(
    filename = file.path(response_out_dir, paste0("observed_vs_predicted_testset_", response_name, ".pdf")),
    plot = p,
    width = FIG_WIDTH,
    height = 5.0
  )
  
  p
}

# =========================================================
# 8. Read prepared 2-m local morphology aggregated by 200-m grid x class
# =========================================================
# Run local_morphology_2m_to_100m_class.py first. 2-m class source:
# 
CLASS_SAMPLE_CSV <- ""
FEATURE_COLUMNS <- c("building_cover", "building_h_mean", "canopy_h_mean",
                     "evergreen_cover", "deciduous_cover", "adb_m",
                      "adt_m")  
OPTIONAL_FEATURES <- c("eos_mean_doy")
FEATURE_COLUMNS <- c(FEATURE_COLUMNS, OPTIONAL_FEATURES)
SELECTION_FILE <- ""
if (!file.exists(SELECTION_FILE)) stop("Run 03b correlation/iterative VIF notebook first")
selected_input <- readr::read_csv(SELECTION_FILE,show_col_types=FALSE)$feature
if (!length(selected_input) || anyNA(selected_input) || anyDuplicated(selected_input) ||
    !all(selected_input %in% FEATURE_COLUMNS)) stop("Invalid selected feature list")
FEATURE_COLUMNS <- selected_input
candidate_vars_base <- FEATURE_COLUMNS
FEATURE_PATHS <- NULL
MIN_CLASS_PIXELS <- 1L # Original no minimum-area constraint; area weights downweight small samples.
if (!file.exists(CLASS_SAMPLE_CSV)) stop("Run shared-sample aggregation first:",CLASS_SAMPLE_CSV)
if (!file.exists(file.path(dirname(CLASS_SAMPLE_CSV),"COMPLETE.json"))) stop("PCA clustering stage is incomplete")
dat_model <- readr::read_csv(CLASS_SAMPLE_CSV,show_col_types=FALSE)
required_columns <- c("grid_id","grid_row","grid_col","class_label","cluster","area_m2","n_pixels",
                      FEATURE_COLUMNS,names(RESPONSE_PATHS))
if (!all(required_columns %in% names(dat_model)))
  stop("Sample table is missing columns:",paste(setdiff(required_columns,names(dat_model)),collapse=", "))
if (anyDuplicated(dat_model[,c("grid_id","class_label")])) stop("Duplicate grid_id x class_label samples.")
# No response-specific filtering may change the common cohort.
stopifnot("cluster" %in% names(dat_model), !anyNA(dat_model$cluster),
          !anyDuplicated(dat_model$sample_id), all(dat_model$area_m2>0),
          all(is.finite(as.matrix(dat_model[,c(setdiff(FEATURE_COLUMNS, OPTIONAL_FEATURES),names(RESPONSE_PATHS),"area_m2")]))))
CLASS_CODES <- 1L # one global job; retain all original cluster labels
stopifnot(all(BLOCK_SIZES>=200), all(BLOCK_SIZES %% 200 == 0))
if (any(is.infinite(as.matrix(dat_model[,intersect(FEATURE_COLUMNS, OPTIONAL_FEATURES),drop=FALSE])))) stop("EOS contains infinity")
selected_vars <- FEATURE_COLUMNS
saveRDS(list(class_sample_csv=CLASS_SAMPLE_CSV,class_codes=CLASS_CODES,
             block_sizes=BLOCK_SIZES,repeats=N_REPEATS,seed=SEED_BASE,
             features=FEATURE_COLUMNS,weight_definition="train-area / train-mean-area"),
        file.path(out_dir,"run_config.rds"))
# =========================================================
# 9. Fit native XGBoost for one response
# =========================================================

fit_one_response_xgb <- function(dat_model, response_name, selected_vars, out_dir) {
  cat("Fitting native XGBoost:", response_name, " | Block:", BLOCK_M, "m\n")
  
  response_out_dir <- file.path(out_dir, response_name)
  dir.create(response_out_dir, recursive = TRUE, showWarnings = FALSE)
  
  model_data <- dat_model %>%
    select(all_of(c(response_name, selected_vars, "grid_id", "grid_row", "grid_col", "class_label", "cluster", "area_m2"))) %>%
    filter(if_all(all_of(c(response_name, setdiff(selected_vars, OPTIONAL_FEATURES))), ~ is.finite(.x)))
  
  X_all <- model_data[, selected_vars, drop = FALSE]
  y_all <- as.numeric(model_data[[response_name]])
  
  
  run_one_repeat <- function(repeat_id) {
    repeat_seed <- SEED_BASE + repeat_id - 1
    
    block <- paste(model_data$grid_row %/% (BLOCK_M/200), model_data$grid_col %/% (BLOCK_M/200), sep="_")
    set.seed(repeat_seed)
    blocks <- sample(unique(block))
    if(length(blocks)<10) stop("Insufficient valid spatial blocks.")
    train_blocks <- blocks[seq_len(floor(length(blocks)*TRAIN_FRAC))]
    train_idx <- which(block %in% train_blocks)
    test_idx <- setdiff(seq_len(nrow(model_data)), train_idx)
    
    x_train <- X_all[train_idx, , drop = FALSE]
    y_train <- y_all[train_idx]
    x_test <- X_all[test_idx, , drop = FALSE]
    y_test <- y_all[test_idx]
    
    x_train_mat <- make_numeric_matrix(x_train, selected_vars)
    x_test_mat <- make_numeric_matrix(x_test, selected_vars)
    
    if (any(!is.finite(y_train))) stop("Non-finite values found in y_train.")
    if (any(is.infinite(x_train_mat))) stop("Infinite values found in x_train.")
    if (sd(y_train, na.rm = TRUE) == 0) stop("y_train has zero variance in this repeat.")
    
    # Normalization is based only on outer training data.
    train_area_mean <- mean(model_data$area_m2[train_idx])
    w_train <- model_data$area_m2[train_idx] / train_area_mean
    w_test <- model_data$area_m2[test_idx] / train_area_mean
    dtrain <- make_dmatrix(x_train_mat, y_train, weights=w_train)
    # Test DMatrix is unweighted; reported standard metrics remain unchanged.
    dtest <- make_dmatrix(x_test_mat, y_test)
    
    set.seed(repeat_seed + 1000)
    tb <- sample(unique(block[train_idx]))
    counts <- table(block[train_idx]); tb <- tb[order(-as.numeric(counts[tb]))]
    load <- rep(0, CV_FOLDS); assignment <- setNames(integer(length(tb)),tb)
    for(b in tb) { k <- which.min(load); assignment[b] <- k; load[k] <- load[k]+counts[b] }
    fid <- unname(assignment[block[train_idx]])
    folds <- lapply(seq_len(CV_FOLDS),function(k) which(fid==k))
    
    membership <- model_data[,c("grid_id","grid_row","grid_col","class_label","cluster")]
    membership$block_id <- block; membership$dataset <- "test"; membership$inner_fold <- NA_integer_
    membership$dataset[train_idx] <- "train"; membership$inner_fold[train_idx] <- fid
    write_csv(membership,file.path(response_out_dir,paste0("split_",repeat_id,".csv")))
    write_csv(as.data.frame(table(block)),file.path(response_out_dir,paste0("block_counts_",repeat_id,".csv")))
    
    
    # p_split<-ggplot(membership,aes(grid_col,-grid_row,fill=dataset))+geom_raster()+coord_equal()+theme_paper()
    # save_ggplot(p_split,file.path(response_out_dir,paste0("split_",repeat_id,".png")),8,8)
    
    for(k in seq_len(CV_FOLDS)) if(length(folds[[k]])<2 || sd(y_train[folds[[k]]])==0) stop("Validation fold has too few samples or a constant response.")
    
    
    cv_results <- run_xgb_cv_grid(
      dtrain = dtrain, tune_grid = xgb_tune_grid, folds = folds,
      response_name = response_name, repeat_id = repeat_id,
      repeat_seed = repeat_seed, response_out_dir = response_out_dir,
      xgb_engine_nthread = 1  # Use one XGBoost thread per worker to avoid nested parallelism.
    )
    
    write_csv(cv_results,file.path(response_out_dir,paste0("tuning_",repeat_id,".csv")))
    best_tune <- select_best_tune(cv_results)
    
    best_params <- list(
      booster = "gbtree", objective = "reg:squarederror", eval_metric = "rmse",
      max_depth = as.integer(best_tune$max_depth[[1]]),
      eta = as.numeric(best_tune$eta[[1]]),
      gamma = as.numeric(best_tune$gamma[[1]]),
      colsample_bytree = as.numeric(best_tune$colsample_bytree[[1]]),
      min_child_weight = as.numeric(best_tune$min_child_weight[[1]]),
      subsample = as.numeric(best_tune$subsample[[1]]),
      lambda = 1, alpha = 0, nthread = 1 # One thread per worker.
    )
    
    final_model <- xgb.train(
      params = best_params, data = dtrain,
      nrounds = as.integer(best_tune$iter[[1]]), evals = list(train = dtrain), verbose = 0
    )
    
    pred_train <- predict(final_model, dtrain)
    pred_test <- predict(final_model, dtest)
    
    metrics_train <- calc_metrics(obs = y_train, pred = pred_train) %>% mutate(response = response_name, repeat_id = repeat_id, dataset = "train")
    metrics_test <- calc_metrics(obs = y_test, pred = pred_test) %>% mutate(response = response_name, repeat_id = repeat_id, dataset = "test")
    
    # Supplementary area-weighted OUTER-test performance, never training scores.
    weighted_metrics <- function(obs,pred,area) {
      ok <- is.finite(obs)&is.finite(pred)&is.finite(area)&area>0
      obs<-obs[ok];pred<-pred[ok];area<-area[ok]
      if(length(obs)<2) return(c(R2_w=NA_real_,rmse_w=NA_real_,mae_w=NA_real_))
      mu<-sum(area*obs)/sum(area)
      sst<-sum(area*(obs-mu)^2)
      c(R2_w=if(sst>0) 1-sum(area*(obs-pred)^2)/sst else NA_real_,
        rmse_w=sqrt(sum(area*(obs-pred)^2)/sum(area)),
        mae_w=sum(area*abs(obs-pred))/sum(area))
    }
    train_wm <- weighted_metrics(y_train,pred_train,model_data$area_m2[train_idx])
    test_wm <- weighted_metrics(y_test,pred_test,model_data$area_m2[test_idx])
    metrics_train <- cbind(metrics_train,as.list(train_wm))
    metrics_test <- cbind(metrics_test,as.list(test_wm))

    imp_raw <- xgb.importance(feature_names = selected_vars, model = final_model)
    gain_imp <- fill_gain_importance(imp_raw, selected_vars, response_name, repeat_id)
    
    shap_mat_test <- as.matrix(predict(final_model, newdata = dtest, predcontrib = TRUE))
    shap_df_test <- as.data.frame(shap_mat_test)
    
    if (all(selected_vars %in% names(shap_df_test))) {
      shap_values_test <- shap_df_test[, selected_vars, drop = FALSE]
    } else {
      shap_values_test <- shap_df_test[, seq_along(selected_vars), drop = FALSE]
      names(shap_values_test) <- selected_vars
    }
    
    shap_imp <- data.frame(
      response = response_name, repeat_id = repeat_id, Feature = selected_vars,
      mean_abs_SHAP = colSums(abs(as.matrix(shap_values_test))*model_data$area_m2[test_idx])/sum(model_data$area_m2[test_idx]),
      mean_SHAP = colSums(as.matrix(shap_values_test)*model_data$area_m2[test_idx])/sum(model_data$area_m2[test_idx])
    )
    
    
    saveRDS(final_model,file.path(response_out_dir,paste0("model_",repeat_id,".rds")))
    prediction_table <- model_data[test_idx,c("grid_id","grid_row","grid_col","class_label","cluster","area_m2")]
    prediction_table$observed <- y_test; prediction_table$predicted <- pred_test
    write_csv(prediction_table,file.path(response_out_dir,paste0("predictions_",repeat_id,".csv")))
    write_csv(bind_cols(prediction_table, as.data.frame(x_test), setNames(as.data.frame(shap_values_test),paste0("SHAP_",selected_vars))),
              file.path(response_out_dir,paste0("shap_",repeat_id,".csv")))
    
    # Return lightweight summaries; retain large matrices on disk.
    list(
      metrics = bind_rows(metrics_train, metrics_test),
      best_tune = best_tune %>% mutate(response = response_name, repeat_id = repeat_id, seed = repeat_seed) %>% select(response, repeat_id, seed, everything()),
      gain_imp = gain_imp,
      shap_imp = shap_imp
    )
  }
  
  
  available_cores <- parallel::detectCores()
  if (is.na(available_cores)) available_cores <- 2L
  n_cores <- max(1L, min(available_cores - 1L, N_REPEATS))
  cl <- makeCluster(n_cores)
  on.exit({try(parallel::stopCluster(cl), silent=TRUE); foreach::registerDoSEQ()}, add=TRUE)
  registerDoParallel(cl)
  cat("Running", N_REPEATS, "repeats using", n_cores, "parallel cores...\n")
  
  
  
  
  results <- foreach(
    i = 1:N_REPEATS,
    .packages = c("dplyr", "readr", "ggplot2", "xgboost", "mgcv", "tidyr"),
    .export = c("calc_metrics", "fill_gain_importance", 
                "run_xgb_cv_grid", "select_best_tune", "make_numeric_matrix", 
                "make_dmatrix", "extract_cv_best_metric", "SEED_BASE", 
                "TRAIN_FRAC", "CV_FOLDS", "xgb_tune_grid", "BLOCK_M")
  ) %dopar% {
    run_one_repeat(i)
  }
  
  parallel::stopCluster(cl)
  foreach::registerDoSEQ()

  
  repeat_metrics <- lapply(results, `[[`, "metrics")
  repeat_best_tune <- lapply(results, `[[`, "best_tune")
  repeat_gain_importance <- lapply(results, `[[`, "gain_imp")
  repeat_shap_importance <- lapply(results, `[[`, "shap_imp")
  
  metrics_all <- bind_rows(repeat_metrics)
  best_tune_all <- bind_rows(repeat_best_tune)
  gain_importance_all <- bind_rows(repeat_gain_importance)
  shap_importance_all <- bind_rows(repeat_shap_importance)
  
  write_csv(metrics_all, file.path(response_out_dir, paste0("xgb_repeat_metrics_", RUN_TAG, "_", response_name, ".csv")))
  write_csv(best_tune_all, file.path(response_out_dir, paste0("xgb_bestTune_", RUN_TAG, "_", response_name, ".csv")))
  write_csv(gain_importance_all, file.path(response_out_dir, paste0("xgb_gain_importance_", RUN_TAG, "_", response_name, ".csv")))
  write_csv(shap_importance_all, file.path(response_out_dir, paste0("xgb_SHAP_importance_", RUN_TAG, "_", response_name, ".csv")))
  
  # ---------------------------------------------------------
  # Mean ± SD summaries
  # ---------------------------------------------------------
  metrics_mean_sd <- summarise_mean_sd(metrics_all, c("response", "dataset"), c("r", "R2", "rmse", "mae", "R2_w", "rmse_w", "mae_w"))
  gain_mean_sd <- summarise_mean_sd(gain_importance_all, c("response", "Feature"), c("Gain", "Cover", "Frequency")) %>% arrange(desc(Gain_mean))
  shap_mean_sd <- summarise_mean_sd(shap_importance_all, c("response", "Feature"), c("mean_abs_SHAP", "mean_SHAP")) %>% arrange(desc(mean_abs_SHAP_mean))
  
  write_csv(metrics_mean_sd, file.path(response_out_dir, paste0("xgb_metrics_mean_sd_", response_name, ".csv")))
  write_csv(gain_mean_sd, file.path(response_out_dir, paste0("xgb_gain_importance_mean_sd_", response_name, ".csv")))
  write_csv(shap_mean_sd, file.path(response_out_dir, paste0("xgb_SHAP_importance_mean_sd_", response_name, ".csv")))
  
  # ---------------------------------------------------------
  
  # ---------------------------------------------------------

  test_metrics <- metrics_all %>% filter(dataset == "test")
  median_rmse <- median(test_metrics$rmse_w, na.rm = TRUE)
  representative_repeat_id <- test_metrics %>%
    mutate(abs_diff = abs(rmse_w - median_rmse)) %>% arrange(abs_diff) %>% slice(1) %>% pull(repeat_id)
  
  
  rep_shap_csv <- read_csv(file.path(response_out_dir, paste0("shap_", representative_repeat_id, ".csv")), show_col_types = FALSE)
  representative_object <- list(
    x_test = rep_shap_csv[, selected_vars],
    shap_values_test = rep_shap_csv[, paste0("SHAP_", selected_vars)],
    y_test = rep_shap_csv$observed,
    pred_test = rep_shap_csv$predicted,
    classes = rep_shap_csv$class_label,
    shap_importance = results[[representative_repeat_id]]$shap_imp
  )
  
  names(representative_object$shap_values_test) <- selected_vars
  
  representative_model <- readRDS(file.path(response_out_dir, paste0("model_", representative_repeat_id, ".rds")))
  saveRDS(representative_model, file.path(response_out_dir, paste0("representative_xgb_model_", response_name, ".rds")))
  
  tryCatch({
    xgb.save(representative_model, file.path(response_out_dir, paste0("representative_xgb_model_", response_name, ".json")))
  }, error = function(e) {
    cat("xgb.save failed but RDS model was saved:", conditionMessage(e), "\n")
  })
  
  representative_info <- test_metrics %>%
    filter(repeat_id == representative_repeat_id) %>%
    mutate(representative_reason = "weighted test RMSE closest to median weighted test RMSE across repeats")
  write_csv(representative_info, file.path(response_out_dir, paste0("representative_repeat_info_", response_name, ".csv")))
  
  
  plot_observed_vs_predicted(representative_object$y_test, representative_object$pred_test, response_name, response_out_dir)
  
  shap_tables <- make_shap_dependence_tables(
    test_features = representative_object$x_test,
    sample_weights = rep_shap_csv$area_m2,
    shap_values = representative_object$shap_values_test,
    response_name = response_name,
    # Rank by mean importance across repeats; scatter points use the representative repeat.
    shap_importance = shap_mean_sd %>% transmute(Feature, mean_abs_SHAP = mean_abs_SHAP_mean),
    smooth_k = SHAP_SMOOTH_K, grid_n = SHAP_GRID_N
  )
  
  write_csv(shap_tables$point_df, file.path(response_out_dir, paste0("SHAP_dependence_testset_points_", response_name, ".csv")))
  write_csv(shap_tables$smooth_df, file.path(response_out_dir, paste0("SHAP_dependence_testset_smooth_", response_name, ".csv")))
  
  shap_dependence_plot <- plot_shap_dependence(shap_tables$point_df, shap_tables$smooth_df, response_name, response_out_dir)
  
  plot_importance_mean_sd(
    importance_df = gain_mean_sd, response_name = response_name,
    response_out_dir = response_out_dir, value_mean = "Gain_mean",
    value_sd = "Gain_sd", file_prefix = "xgb_importance_Gain_mean_sd", y_lab = "Gain"
  )
  
  shap_importance_plot <- plot_importance_mean_sd(
    importance_df = shap_mean_sd, response_name = response_name,
    response_out_dir = response_out_dir, value_mean = "mean_abs_SHAP_mean",
    value_sd = "mean_abs_SHAP_sd", file_prefix = "xgb_importance_SHAP_mean_sd",
    y_lab = "Mean absolute SHAP value", save_plot = FALSE
  )
  
  combine_shap_dependence_importance(
    shap_dependence_plot = shap_dependence_plot,
    shap_importance_plot = shap_importance_plot,
    response_name = response_name, response_out_dir = response_out_dir
  )
  
  summary_row <- metrics_mean_sd %>%
    filter(dataset == "test") %>%
    mutate(
      n_repeats = N_REPEATS, train_fraction = TRAIN_FRAC, cv_folds = CV_FOLDS,
      n_features = length(selected_vars), selected_variables = paste(selected_vars, collapse = "; "),
      weight_setting = "class area weighted, normalized by outer training mean area", xgb_engine = "native_xgb.cv_plus_xgb.train"
    )
  
  list(
    metrics_all = metrics_all, metrics_mean_sd = metrics_mean_sd,
    best_tune_all = best_tune_all, gain_importance_all = gain_importance_all,
    gain_mean_sd = gain_mean_sd, shap_importance_all = shap_importance_all,
    shap_mean_sd = shap_mean_sd, summary = summary_row
  )
}

# =========================================================

# Class-specific spatial block hold-out, inner spatial 5-fold CV.
# All grid-class records use the original aligned 200-m grid origin.
all_summary <- list()
class_status <- list()
class_audit <- list()
for (class_code in CLASS_CODES) {
  class_data <- dat_model
  for (resp in RESPONSES) {
    ok <- apply(is.finite(as.matrix(class_data[,c(setdiff(selected_vars, OPTIONAL_FEATURES),resp),drop=FALSE])),1,all)
    class_audit[[paste(class_code,resp)]] <- data.frame(
      class_code=class_code,response=resp,total_grids=nrow(class_data),
      complete_grids=sum(ok),excluded_grids=sum(!ok))
  }
}
write_csv(bind_rows(class_audit),file.path(out_dir,"class_sample_audit.csv"))

if (!PREPARE_ONLY) for (BLOCK_M in BLOCK_SIZES) {
  for (class_code in CLASS_CODES) {
    class_data <- dat_model
    class_dir <- file.path(out_dir,paste0("block_",BLOCK_M))
    dir.create(class_dir,recursive=TRUE,showWarnings=FALSE)
    for (resp in RESPONSES) {
      key <- paste(BLOCK_M,class_code,resp,sep="_")
      cat("Class:",class_code,"Response:",resp,"Block:",BLOCK_M,"m\n")
      error_message <- NULL
      z <- tryCatch(fit_one_response_xgb(class_data,resp,selected_vars,class_dir),
                    error=function(e) {error_message <<- conditionMessage(e); NULL})
      if (is.null(z)) {
        class_status[[key]] <- data.frame(block_m=BLOCK_M,class_code=class_code,response=resp,
                                         status="failed",message=error_message)
        warning("Class ",class_code," / ",resp," / ",BLOCK_M,"m: ",error_message,call.=FALSE)
      } else {
        z$metrics_mean_sd$class_code <- class_code
        z$metrics_mean_sd$block_m <- BLOCK_M
        all_summary[[key]] <- z$metrics_mean_sd
        class_status[[key]] <- data.frame(block_m=BLOCK_M,class_code=class_code,response=resp,
                                         status="complete",message="")
        write_csv(bind_rows(all_summary),file.path(out_dir,"class_metrics_mean_sd.csv"))
      }
      write_csv(bind_rows(class_status),file.path(out_dir,"class_run_status.csv"))
    }
  }
}
if (!PREPARE_ONLY && length(all_summary)>0) {
  comparison <- bind_rows(all_summary) %>% filter(dataset=="test") %>%
    mutate(class_label=factor(class_code,levels=CLASS_CODES))
  for (metric in c("R2_w","rmse_w","mae_w")) {
    y_col <- paste0(metric,"_mean"); sd_col <- paste0(metric,"_sd")
    p <- ggplot(comparison,aes(x=class_label,y=.data[[y_col]],color=response)) +
      geom_point() +
      geom_errorbar(aes(ymin=.data[[y_col]]-.data[[sd_col]],
                        ymax=.data[[y_col]]+.data[[sd_col]]),width=0.2) +
      facet_wrap(~response,scales=if(metric=="R2_w") "fixed" else "free_y") +
      scale_x_discrete(drop=FALSE) + theme_paper() +
      labs(x="Cluster",y=metric,subtitle="Area-weighted held-out metrics; mean +/- SD across repeats")
    save_ggplot(p,file.path(out_dir,paste0("class_comparison_",metric,".png")),10,4.5)
    save_ggplot(p,file.path(out_dir,paste0("class_comparison_",metric,".pdf")),10,4.5)
  }
}
if (!PREPARE_ONLY && any(vapply(class_status,function(x) x$status=="failed",logical(1))))
  warning("Some class/response fits failed; inspect class_run_status.csv. Outputs are incomplete.",call.=FALSE)
cat("Outputs:",out_dir,"\n")
