

# Predict cluster labels from step 03 using the predictors selected in step 03b.


# SHAP contributions are on the class raw-margin scale.


ROOT <- ""
SAMPLE_CSV <- file.path(ROOT, "clustering/sample_cluster_membership.csv")
SELECTION_CSV <- file.path(ROOT, "diagnostics/selected_features.csv")
OUT_DIR <- file.path(ROOT, "xgboost_cluster_classification")

PREPARE_ONLY <- FALSE
GRID_M <- 200
BLOCK_SIZES <- c(200,400,600)
N_REPEATS <- 10
TRAIN_FRAC <- 0.8
CV_FOLDS <- 5
SEED_BASE <- 42
XGB_NTHREAD <- 4  
EARLY_STOP <- 30
MAX_SPLIT_ATTEMPTS <- 100
SHAP_TOP_N <- 6
SHAP_SMOOTH_K <- 10
SHAP_GRID_N <- 200
PLOT_Q_LOW <- 0.005
PLOT_Q_HIGH <- 0.995

# Display names do not change training labels.
CLUSTER_NAMES <- NULL
FEATURE_POOL <- c("building_cover", "building_h_mean", "canopy_h_mean",
                  "evergreen_cover", "deciduous_cover", "adb_m", "adt_m")
OPTIONAL_FEATURES <- c("eos_mean_doy")
FEATURE_POOL <- c(FEATURE_POOL, OPTIONAL_FEATURES)
FEATURE_LABELS <- c(building_cover="BCF (0-1)", building_h_mean="MBH (m)",
                    canopy_h_mean="MCH (m)", evergreen_cover="ECF (0-1)",
                    deciduous_cover="DCF (0-1)", adb_m="MDNB (m)", adt_m="MDNTC (m)", eos_mean_doy="EOS (DOY)")

TUNE_GRID <- expand.grid(
  max_depth=c(4,8,12), 
  eta=c(0.02,0.05),
  gamma=c(0.02,0.05), 
  colsample_bytree=c(0.9,1),
  min_child_weight=c(5,10), 
  subsample=0.8, 
  nrounds=1200)


write_table <- function(x, path) readr::write_csv(x, path, na="")
require_columns <- function(x, cols) {
  miss <- setdiff(cols, names(x))
  if (length(miss)) stop("Missing columns:", paste(miss, collapse=", "))
}
all_classes <- function(y, K) all(tabulate(y+1L, nbins=K)>0)

make_spatial_split <- function(block, y, K, seed) {
  
  # Retry block assignment for missing training classes, independently of prediction performance.
  ub <- unique(block)
  nt <- floor(length(ub)*TRAIN_FRAC)
  if (length(ub)<10L || nt<CV_FOLDS || nt>=length(ub))
    stop("Insufficient spatial blocks for the holdout and cross-validation settings.")
  for (attempt in seq_len(MAX_SPLIT_ATTEMPTS)) {
    split_seed <- seed+(attempt-1L)*10000L
    set.seed(split_seed)
    shuffled <- sample(ub)
    tr <- which(block %in% shuffled[seq_len(nt)])
    te <- which(!block %in% shuffled[seq_len(nt)])
    if (!all_classes(y[tr], K)) next
    set.seed(split_seed+1000L)
    tb <- sample(unique(block[tr]))
    counts <- table(block[tr])
    tb <- tb[order(-as.numeric(counts[tb]))]
    load <- numeric(CV_FOLDS)
    assignment <- setNames(integer(length(tb)), tb)
    for (b in tb) {
      k <- which.min(load)
      assignment[b] <- k
      load[k] <- load[k]+counts[b]
    }
    fid <- unname(assignment[block[tr]])
    folds <- lapply(seq_len(CV_FOLDS), function(k) which(fid==k))
    valid <- vapply(folds, function(f) length(f)>0L &&
                      all_classes(y[tr][-f], K), logical(1))
    if (all(valid)) return(list(train=tr, test=te, fid=fid, folds=folds,
                               seed=split_seed, attempt=attempt))
  }
  stop("Training folds still lack classes after repeated block assignment.",
       "Reduce CV_FOLDS or revise block-level validation.")
}

classification_metrics <- function(y, prob, w, labels) {
  K <- length(labels)
  stopifnot(nrow(prob)==length(y), ncol(prob)==K, all(is.finite(prob)),
            all(prob>=0), all(abs(rowSums(prob)-1)<1e-5), all(w>0))
  pred <- max.col(prob, ties.method="first")-1L
  cm <- matrix(0, K, K, dimnames=list(actual=labels, predicted=labels))
  for (i in seq_len(K)) for (j in seq_len(K))
    cm[i,j] <- sum(w[y==i-1L & pred==j-1L])
  support <- rowSums(cm)
  predicted <- colSums(cm)
  recall <- ifelse(support>0, diag(cm)/support, NA_real_)
  precision <- ifelse(predicted>0, diag(cm)/predicted, NA_real_)
  # F1=0 for a supported class never predicted; unsupported actual classes are NA.
  f1 <- ifelse(support>0, 2*diag(cm)/(support+predicted), NA_real_)
  onehot <- diag(K)[y+1L,,drop=FALSE]
  ptrue <- pmax(prob[cbind(seq_along(y), y+1L)], 1e-15)
  summary <- data.frame(accuracy=sum(diag(cm))/sum(w),
    balanced_accuracy=mean(recall, na.rm=TRUE), macro_F1=mean(f1, na.rm=TRUE),
    logloss=-sum(w*log(ptrue))/sum(w),
    brier=sum(w*rowSums((prob-onehot)^2))/sum(w),
    n_classes_present=sum(support>0))
  list(summary=summary,
       per_class=data.frame(cluster=labels, support=support, precision=precision,
                            recall=recall, F1=f1),
       confusion=as.data.frame(as.table(cm), responseName="weight"))
}

model_params <- function(row, K, seed) {
  c(list(objective="multi:softprob", num_class=K, eval_metric="mlogloss",
         tree_method="hist", nthread=XGB_NTHREAD, seed=seed),
    as.list(row[c("max_depth","eta","gamma","colsample_bytree",
                  "min_child_weight","subsample")]))
}

save_plot <- function(p, stem, width=10, height=6) {
  ggplot2::ggsave(paste0(stem,".png"), p, width=width, height=height, dpi=300, bg="white")
  ggplot2::ggsave(paste0(stem,".pdf"), p, width=width, height=height,
                 device=grDevices::cairo_pdf, bg="white")
}

plot_explanations <- function(points, importance, features, label, directory) {
  imp <- importance[order(-importance$mean_abs_SHAP_mean),]
  imp$Feature_plot <- factor(imp$Feature, levels=rev(imp$Feature))
  p <- ggplot2::ggplot(imp, ggplot2::aes(x=mean_abs_SHAP_mean,y=Feature_plot))+
    ggplot2::geom_col(fill="#2C7FB8")+
    ggplot2::scale_x_continuous(expand=ggplot2::expansion(mult=c(0,0.05)))+
    ggplot2::labs(x="Mean absolute SHAP",y=NULL,title=label)+
    ggplot2::theme_bw(base_size=13)
  save_plot(p,file.path(directory,"SHAP_importance"))
  plots <- list(); curves <- list()
  for (v in head(imp$Feature, SHAP_TOP_N)) {
    d <- data.frame(x=points[[v]], shap=points[[paste0("SHAP_",v)]], w=points$area_m2)
    # Quantiles restrict plot display only, not training or importance calculations.
    # Missing EOS remains in training and SHAP importance, but has no numeric x coordinate.
    d <- d[is.finite(d$x) & is.finite(d$shap),,drop=FALSE]
    if (!nrow(d)) {
      plots[[v]] <- ggplot2::ggplot()+ggplot2::annotate("text",x=0,y=0,label="No observed EOS values")+
        ggplot2::labs(x=unname(FEATURE_LABELS[v]),y="SHAP (class margin)")+ggplot2::theme_bw()
      next
    }
    bounds <- quantile(d$x,c(PLOT_Q_LOW,PLOT_Q_HIGH),names=FALSE)
    d <- d[d$x>=bounds[1] & d$x<=bounds[2],]
    curve <- NULL
    nu <- length(unique(d$x))
    if (nrow(d)>=50L && nu>=4L) {
      ku <- min(SHAP_SMOOTH_K,nu-1L)
      d$w <- d$w/mean(d$w)
      smooth <- tryCatch(mgcv::gam(shap~s(x,k=ku),data=d,weights=w,method="REML"),
                         error=function(e) { warning(conditionMessage(e)); NULL })
      if (!is.null(smooth)) {
        curve <- data.frame(x=seq(min(d$x),max(d$x),length.out=SHAP_GRID_N))
        pr <- predict(smooth,curve,se.fit=TRUE,unconditional=TRUE)
        curve$fit <- as.numeric(pr$fit)
        curve$lower <- curve$fit-1.96*as.numeric(pr$se.fit)
        curve$upper <- curve$fit+1.96*as.numeric(pr$se.fit)
        curves[[v]] <- data.frame(variable=v,curve)
      }
    }
    p <- ggplot2::ggplot(d,ggplot2::aes(x=x,y=shap))+
      ggplot2::geom_point(color="#2C7FB8",alpha=0.22,size=0.4)+
      ggplot2::geom_hline(yintercept=0,linetype=2,color="grey45")+
      ggplot2::labs(x=unname(FEATURE_LABELS[v]),y="SHAP (class margin)")+
      ggplot2::theme_bw(base_size=13)
    if (!is.null(curve)) {
      p <- p+ggplot2::geom_ribbon(data=curve,ggplot2::aes(x=x,ymin=lower,ymax=upper),
                    inherit.aes=FALSE,fill="#FF6699",alpha=0.25)+
        ggplot2::geom_line(data=curve,ggplot2::aes(x=x,y=fit),inherit.aes=FALSE,
                           color="#CC2200",linewidth=0.8)
      ix <- which(head(curve$fit,-1)*tail(curve$fit,-1)<0)
      roots <- curve$x[ix]-curve$fit[ix]*
        (curve$x[ix+1L]-curve$x[ix])/(curve$fit[ix+1L]-curve$fit[ix])
      if (length(roots)) p <- p+ggplot2::geom_vline(xintercept=roots,linetype=2,color="grey45")
    }
    plots[[v]] <- p
  }
  if (length(curves)) write_table(dplyr::bind_rows(curves),file.path(directory,"SHAP_smooth.csv"))
  if (length(plots)) save_plot(patchwork::wrap_plots(plots,ncol=3),
      file.path(directory,"SHAP_dependence_top6"),12,3.3*ceiling(length(plots)/3))
}


main <- function() {
  packages <- c("readr","dplyr","ggplot2","xgboost","mgcv","patchwork")
  missing <- packages[!vapply(packages,requireNamespace,logical(1),quietly=TRUE)]
  if (length(missing)) stop("Install required R packages: install.packages(c(",
                             paste(sprintf('"%s"',missing),collapse=","),"))")
  
  if (utils::packageVersion("xgboost") < "3.0.0") stop("xgboost >= 3.0.0 is required.")
  stopifnot(all(BLOCK_SIZES>=GRID_M),all(BLOCK_SIZES%%GRID_M==0),
            N_REPEATS>=1L,CV_FOLDS>=2L,TRAIN_FRAC>0,TRAIN_FRAC<1)
  if (!file.exists(file.path(dirname(SAMPLE_CSV),"COMPLETE.json")))
    stop("Step 03 clustering is incomplete: COMPLETE.json is missing.")
  if (!file.exists(SAMPLE_CSV) || !file.exists(SELECTION_CSV))
    stop("Missing step 03 sample table or step 03b feature list.")
  selection <- readr::read_csv(SELECTION_CSV,show_col_types=FALSE)
  require_columns(selection,"feature")
  features <- selection$feature
  if (!length(features) || anyNA(features) || anyDuplicated(features) ||
      !all(features %in% FEATURE_POOL)) stop("Invalid selected-feature list.")
  dat <- as.data.frame(readr::read_csv(SAMPLE_CSV,show_col_types=FALSE))
  metadata <- c("sample_id","grid_id","grid_row","grid_col","class_label","cluster","area_m2")
  require_columns(dat,c(metadata,features))
  for (v in intersect(features,OPTIONAL_FEATURES)) {
    if (all(is.na(dat[[v]]))) dat[[v]] <- as.numeric(dat[[v]])
  }
  numeric_cols <- c("grid_row","grid_col","area_m2",features)
  if (!all(vapply(dat[numeric_cols],is.numeric,logical(1))) ||
      !all(is.finite(as.matrix(dat[setdiff(numeric_cols,OPTIONAL_FEATURES)]))) ||
      any(is.infinite(as.matrix(dat[intersect(numeric_cols,OPTIONAL_FEATURES)]))) || any(dat$area_m2<=0) ||
      anyNA(dat[metadata]) || anyDuplicated(dat$sample_id) ||
      anyDuplicated(dat[c("grid_id","class_label")])) stop("Shared samples contain missing, duplicate, or nonfinite values.")
  if (any(dat$grid_row!=floor(dat$grid_row)) || any(dat$grid_col!=floor(dat$grid_col)))
    stop("grid_row/col must be integer indices on the 200 m grid.")
  dat$cluster <- as.character(dat$cluster)
  if (any(!nzchar(trimws(dat$cluster)))) stop("Cluster labels are empty.")
  labels <- sort(unique(dat$cluster))
  K <- length(labels)
  if (K<2L) stop("At least two clusters are required.")
  names_display <- paste("Cluster",labels)
  if (!is.null(CLUSTER_NAMES)) {
    if (is.null(names(CLUSTER_NAMES)) || !all(labels %in% names(CLUSTER_NAMES)))
      stop("CLUSTER_NAMES must name every cluster label.")
    names_display <- unname(CLUSTER_NAMES[labels])
  }
  mapping <- data.frame(cluster=labels,label_id=seq_len(K)-1L,display_name=names_display)
  y <- match(dat$cluster,labels)-1L
  X <- as.matrix(dat[features]); storage.mode(X) <- "double"
  if (dir.exists(OUT_DIR) && length(list.files(OUT_DIR,all.files=TRUE,no..=TRUE)))
    stop("Output directory is not empty:",OUT_DIR)
  dir.create(OUT_DIR,recursive=TRUE,showWarnings=FALSE)
  write_table(mapping,file.path(OUT_DIR,"cluster_label_mapping.csv"))
  write_table(selection,file.path(OUT_DIR,"selected_features.csv"))
  write_table(TUNE_GRID,file.path(OUT_DIR,"tuning_grid.csv"))
  config <- list(sample_csv=SAMPLE_CSV,selection_csv=SELECTION_CSV,
    input_md5=tools::md5sum(c(SAMPLE_CSV,SELECTION_CSV)),features=features,
    mapping=mapping,grid_m=GRID_M,block_sizes=BLOCK_SIZES,repeats=N_REPEATS,
    train_frac=TRAIN_FRAC,cv_folds=CV_FOLDS,seed=SEED_BASE,
    weights="area_m2 / mean(outer training area_m2); no inverse-class weighting",
    shap="test-set TreeSHAP, raw class margin, importance weighted by area",
    validation="conditional on full-cohort PCA clusters and selected predictors",
    smooth_k=SHAP_SMOOTH_K,grid_n=SHAP_GRID_N,tuning_grid=TUNE_GRID)
  saveRDS(config,file.path(OUT_DIR,"run_config.rds"))
  supports <- list()
  for (bm in BLOCK_SIZES) {
    block <- paste(dat$grid_row%/%(bm/GRID_M),dat$grid_col%/%(bm/GRID_M),sep="_")
    supports[[as.character(bm)]] <- dplyr::bind_rows(lapply(seq_len(K),function(j) {
      ix <- which(y==j-1L)
      data.frame(block_m=bm,cluster=labels[j],n_samples=length(ix),
                 area_m2=sum(dat$area_m2[ix]),n_spatial_blocks=length(unique(block[ix])))
    }))
  }
  write_table(dplyr::bind_rows(supports),file.path(OUT_DIR,"cluster_support.csv"))
  if (PREPARE_ONLY) { message("Input preparation complete."); return(invisible(NULL)) }
  for (bm in BLOCK_SIZES) {
    bd <- file.path(OUT_DIR,paste0("block_",bm)); dir.create(bd)
    block <- paste(dat$grid_row%/%(bm/GRID_M),dat$grid_col%/%(bm/GRID_M),sep="_")
    metrics <- list(); importances <- list(); class_metrics <- list()
    for (r in seq_len(N_REPEATS)) {
      message("Block ",bm," m; repeat ",r,"/",N_REPEATS)
      rd <- file.path(bd,sprintf("repeat_%02d",r)); dir.create(rd)
      sp <- make_spatial_split(block,y,K,SEED_BASE+r-1L)
      tr <- sp$train; te <- sp$test
      membership <- dat[metadata]; membership$block_id <- block
      membership$dataset <- "test"; membership$dataset[tr] <- "train"
      membership$inner_fold <- NA_integer_; membership$inner_fold[tr] <- sp$fid
      write_table(membership,file.path(rd,"split_membership.csv"))
      write_table(data.frame(seed=sp$seed,attempt=sp$attempt),file.path(rd,"split_seed.csv"))
      # Normalize weights by outer-training mean area; evaluate test metrics using original areas.
      wt <- dat$area_m2[tr]/mean(dat$area_m2[tr])
      dtrain <- xgboost::xgb.DMatrix(X[tr,,drop=FALSE],label=y[tr],weight=wt,missing=NA,nthread=XGB_NTHREAD)
      dtest <- xgboost::xgb.DMatrix(X[te,,drop=FALSE],missing=NA,nthread=XGB_NTHREAD)
      tuning <- TUNE_GRID
      tuning$best_iteration <- NA_integer_; tuning$cv_logloss <- NA_real_
      for (g in seq_len(nrow(tuning))) {
        cv <- xgboost::xgb.cv(params=model_params(TUNE_GRID[g,],K,sp$seed),data=dtrain,
          nrounds=TUNE_GRID$nrounds[g],folds=sp$folds,stratified=FALSE,
          early_stopping_rounds=EARLY_STOP,maximize=FALSE,verbose=0)
        log <- as.data.frame(cv$evaluation_log)
        best <- which.min(log$test_mlogloss_mean)
        tuning$best_iteration[g] <- log$iter[best]
        tuning$cv_logloss[g] <- log$test_mlogloss_mean[best]
        write_table(tuning,file.path(rd,"tuning.csv"))
        message("  parameters ",g,"/",nrow(tuning),"; CV logloss=",round(tuning$cv_logloss[g],5))
      }
      best <- which.min(tuning$cv_logloss)
      params <- model_params(TUNE_GRID[best,],K,sp$seed)
      model <- xgboost::xgb.train(params=params,data=dtrain,
                   nrounds=tuning$best_iteration[best],verbose=0)
      xgboost::xgb.save(model,file.path(rd,"model.ubj"))
      write_table(tuning[best,,drop=FALSE],file.path(rd,"best_parameters.csv"))
      prob <- predict(model,dtest,strict_shape=TRUE)
      stopifnot(identical(as.integer(dim(prob)),c(length(te),K)))
      prediction <- dat[te,metadata]
      prediction$predicted_cluster <- labels[max.col(prob,ties.method="first")]
      probability_table <- as.data.frame(prob)
      names(probability_table) <- paste0("prob_label_",seq_len(K)-1L)
      write_table(cbind(prediction,probability_table),file.path(rd,"test_predictions.csv"))
      for (weighting in c("area","equal")) {
        w <- if (weighting=="area") dat$area_m2[te] else rep(1,length(te))
        ev <- classification_metrics(y[te],prob,w,labels)
        metrics[[length(metrics)+1L]] <- cbind(data.frame(repeat_id=r,weighting=weighting),ev$summary)
        class_metrics[[length(class_metrics)+1L]] <- cbind(data.frame(repeat_id=r,weighting=weighting),ev$per_class)
        write_table(ev$confusion,file.path(rd,paste0("confusion_",weighting,".csv")))
      }
      # Construct baseline probabilities from training-area class proportions.
      prior <- vapply(seq_len(K),function(j) sum(dat$area_m2[tr][y[tr]==j-1L]),numeric(1))
      prior <- prior/sum(prior)
      baseline <- classification_metrics(y[te],matrix(rep(prior,each=length(te)),ncol=K),dat$area_m2[te],labels)
      write_table(baseline$summary,file.path(rd,"training_prior_baseline_area.csv"))
      shap <- predict(model,dtest,predcontrib=TRUE,strict_shape=TRUE)
      stopifnot(identical(as.integer(dim(shap)),c(length(te),K,length(features)+1L)))
      margin <- predict(model,dtest,outputmargin=TRUE,strict_shape=TRUE)
      # Check that SHAP contributions plus baseline reconstruct each class margin.
      err <- max(abs(apply(shap,c(1,2),sum)-margin))
      if (!is.finite(err) || err>1e-4*(1+max(abs(margin)))) stop("SHAP additivity check failed.")
      write_table(data.frame(max_additivity_error=err),file.path(rd,"SHAP_check.csv"))
      for (j in seq_len(K)) {
        values <- matrix(shap[,j,seq_along(features)],nrow=length(te),ncol=length(features))
        colnames(values) <- features
        imp <- data.frame(repeat_id=r,cluster=labels[j],Feature=features,
          mean_abs_SHAP=colSums(abs(values)*dat$area_m2[te])/sum(dat$area_m2[te]))
        importances[[length(importances)+1L]] <- imp
        shap_table <- as.data.frame(values); names(shap_table) <- paste0("SHAP_",features)
        points <- cbind(prediction,as.data.frame(X[te,,drop=FALSE]),shap_table)
        points$explained_cluster <- labels[j]
        points$baseline_margin <- shap[,j,length(features)+1L]
        points$class_margin <- margin[,j]; points$class_probability <- prob[,j]
        # Save all test samples for each class score.
        write_table(points,file.path(rd,paste0("SHAP_test_label_",j-1L,".csv")))
      }
      rm(model,dtrain,dtest,shap); invisible(gc())
    }
    mt <- dplyr::bind_rows(metrics); im <- dplyr::bind_rows(importances)
    write_table(mt,file.path(bd,"metrics_all_repeats.csv"))
    write_table(dplyr::bind_rows(class_metrics),file.path(bd,"metrics_per_cluster.csv"))
    write_table(im,file.path(bd,"SHAP_importance_all_repeats.csv"))
    ms <- mt |>
      dplyr::group_by(weighting) |>
      dplyr::summarise(dplyr::across(c(accuracy,balanced_accuracy,macro_F1,logloss,brier),
                        list(mean=mean,sd=stats::sd)),.groups="drop")
    write_table(ms,file.path(bd,"metrics_mean_sd.csv"))
    ims <- im |>
      dplyr::group_by(cluster,Feature) |>
      dplyr::summarise(mean_abs_SHAP_mean=mean(mean_abs_SHAP),
                       mean_abs_SHAP_sd=stats::sd(mean_abs_SHAP),.groups="drop")
    write_table(ims,file.path(bd,"SHAP_importance_mean_sd.csv"))
    # Display the repeat nearest the median test log loss.
    
    am <- mt[mt$weighting=="area",]
    rep_id <- am$repeat_id[which.min(abs(am$logloss-median(am$logloss)))]
    write_table(data.frame(representative_repeat=rep_id),file.path(bd,"representative_repeat.csv"))
    for (j in seq_len(K)) {
      pd <- file.path(bd,paste0("label_",j-1L)); dir.create(pd)
      points <- readr::read_csv(file.path(bd,sprintf("repeat_%02d",rep_id),
                       paste0("SHAP_test_label_",j-1L,".csv")),show_col_types=FALSE)
      plot_explanations(points,as.data.frame(ims[ims$cluster==labels[j],]),features,names_display[j],pd)
    }
    writeLines("Block completed",file.path(bd,"COMPLETE.txt"))
  }
  writeLines("All classification blocks completed",file.path(OUT_DIR,"COMPLETE.txt"))
  message("Saved: ",OUT_DIR)
}


if (!isTRUE(getOption("cluster06.skip_main",FALSE))) main()
