# 200 m paired ablation. Run with Rscript or Source in RStudio.
# Only reduced models are trained. Positive delta means worse after removal.
# Regression evaluation uses test-sample open-space area weights for all models.
library(xgboost)
library(dplyr)
root <- ""
reg_dir <- file.path(root, "xgboost_global")
cls_dir <- file.path(root, "xgboost_cluster_classification")
responses <- c( "S", "G", "C_multiply", "D_z")  # Add "S", "G", "D_z" for other responses.
repeats <- 1:10
read_table <- function(path) as.data.frame(readr::read_csv(path, show_col_types=FALSE))
dat <- read_table(file.path(root, "clustering/sample_cluster_membership.csv"))
features <- readRDS(file.path(reg_dir, "run_config.rds"))$features
stopifnot(identical(features, read_table(file.path(cls_dir, "selected_features.csv"))$feature),
          all(c("adb_m","building_cover") %in% features), all(features %in% names(dat)),
          !anyDuplicated(dat[c("grid_id","class_label")]), all(is.finite(dat$area_m2)), all(dat$area_m2>0))
X <- as.matrix(dat[features])
storage.mode(X) <- "double"
stopifnot(!any(is.infinite(X)), all(is.finite(X[,setdiff(features,"eos_mean_doy"),drop=FALSE])))
labels <- read_table(file.path(cls_dir,"cluster_label_mapping.csv"))
labels <- labels[order(labels$label_id),]
K <- nrow(labels)
stopifnot(identical(as.integer(labels$label_id), seq_len(K)-1L))
class_y <- match(dat$cluster, labels$cluster)-1L
stopifnot(!anyNA(class_y))
params_cols <- c("max_depth","eta","gamma","colsample_bytree","min_child_weight","subsample")

# Preserve the training row order in each archived split.
key <- function(d) paste(d$grid_id,d$class_label,sep="|")
split_indices <- function(path) {
  s <- read_table(path)
  idx <- match(key(s),key(dat))
  stopifnot(length(idx)==nrow(dat), !anyNA(idx), !anyDuplicated(idx),
            all(s$cluster==dat$cluster[idx]), all(s$dataset %in% c("train","test")))
  list(train=idx[s$dataset=="train"],test=idx[s$dataset=="test"])
}
reg_scores <- function(y, p, w) {
  stopifnot(length(y) > 1L, length(y) == length(p), length(y) == length(w),
            all(is.finite(y)), all(is.finite(p)), all(is.finite(w)), all(w > 0))
  error <- y - p
  weighted_mean_y <- weighted.mean(y, w)
  sse <- sum(w * error^2)
  sst <- sum(w * (y - weighted_mean_y)^2)
  c(RMSE = sqrt(sse / sum(w)),
    MAE = weighted.mean(abs(error), w),
    R2 = if (sst > 0) 1 - sse / sst else NA_real_)
}
cls_scores <- function(y,p,w) {
  stopifnot(nrow(p)==length(y),ncol(p)==K,all(is.finite(p)),all(p>=0),all(abs(rowSums(p)-1)<1e-5))
  pred <- max.col(p,ties.method="first")-1L
  cm <- xtabs(w ~ factor(y,levels=0:(K-1)) + factor(pred,levels=0:(K-1)))
  hits <- diag(cm)
  freq <- rowSums(cm)
  c(accuracy=sum(hits)/sum(w), balanced_accuracy=mean(hits/freq,na.rm=TRUE),
    macro_F1=mean(ifelse(freq>0,2*hits/(freq+colSums(cm)),NA_real_),na.rm=TRUE),
    logloss=-weighted.mean(log(pmax(p[cbind(seq_along(y),y+1L)],1e-15)),w),
    brier=weighted.mean(rowSums((p-diag(K)[y+1L,,drop=FALSE])^2),w))
}
out <- file.path(root,paste0("ablation_200m_",format(Sys.time(),"%Y%m%d_%H%M%S")))
if (!dir.create(out)) stop("Cannot create fresh output directory: ",out)
records <- list()
for (target in c(responses,"cluster")) for (r in repeats) {
  classification <- target=="cluster"
  message(target," / repeat ",r)
  if (classification) {
    rd <- file.path(cls_dir,"block_200",sprintf("repeat_%02d",r))
    ix <- split_indices(file.path(rd,"split_membership.csv"))
    best <- read_table(file.path(rd,"best_parameters.csv"))
    seed <- read_table(file.path(rd,"split_seed.csv"))$seed
    pars <- list(objective="multi:softprob",num_class=K,eval_metric="mlogloss",
                 tree_method="hist",seed=seed,nthread=4L)
    rounds <- best$best_iteration
    base <- read_table(file.path(rd,"test_predictions.csv"))
    base_pred <- as.matrix(base[paste0("prob_label_",seq_len(K)-1L)])
    y <- class_y
  } else {
    rd <- file.path(reg_dir,"block_200",target)
    ix <- split_indices(file.path(rd,paste0("split_",r,".csv")))
    tunes <- read_table(file.path(rd,paste0("xgb_bestTune_10runs_",target,".csv")))
    best <- tunes[tunes$repeat_id==r,,drop=FALSE]
    seed <- best$seed
    pars <- list(objective="reg:squarederror",booster="gbtree",eval_metric="rmse",
                 lambda=1,alpha=0,nthread=1L)
    rounds <- best$iter
    base <- read_table(file.path(rd,paste0("predictions_",r,".csv")))
    base_pred <- base$predicted
    y <- dat[[target]]
    stopifnot(all(is.finite(y)), isTRUE(all.equal(base$observed,y[ix$test])))
  }
  tr <- ix$train
  te <- ix$test
  stopifnot(nrow(best)==1L,rounds>=1L,identical(key(base),key(dat[te,])),
            all(base$cluster==dat$cluster[te]),isTRUE(all.equal(base$area_m2,dat$area_m2[te])))
  pars <- c(pars,as.list(best[1,params_cols]))
  for (model in c("full","drop_MDNB","drop_BCF")) {
    p <- base_pred
    if (model!="full") {
      drop <- if (model=="drop_MDNB") "adb_m" else "building_cover"
      cols <- setdiff(features,drop)
      train <- xgb.DMatrix(X[tr,cols,drop=FALSE],label=y[tr],
                           weight=dat$area_m2[tr]/mean(dat$area_m2[tr]))
      test <- xgb.DMatrix(X[te,cols,drop=FALSE])
      set.seed(as.integer(seed))
      fit <- xgb.train(params=pars,data=train,nrounds=as.integer(rounds),verbose=0)
      p <- if (classification) predict(fit,test,strict_shape=TRUE) else predict(fit,test)
    }
    for (weighting in if (classification) c("area","equal") else "area") {
      w <- if (weighting=="area") dat$area_m2[te] else rep(1,length(te))
      scores <- if (classification) cls_scores(y[te],p,w) else reg_scores(y[te],p,w)
      records[[length(records)+1L]] <- data.frame(target,repeat_id=r,model,weighting,
          n_test=length(te),metric=names(scores),value=unname(scores))
    }
  }
}
scores <- bind_rows(records)
baseline <- scores |> filter(model=="full") |> select(target,repeat_id,weighting,metric,full_value=value)
paired <- left_join(scores,baseline,by=c("target","repeat_id","weighting","metric")) |>
  mutate(delta=if_else(metric %in% c("RMSE","MAE","logloss","brier"),
                       value-full_value,full_value-value))
summary_table <- paired |> group_by(target,weighting,metric,model) |>
  summarise(n_repeats=n(),mean_score=mean(value),mean_delta=mean(delta),
            sd_delta=sd(delta),.groups="drop")
wide <- tidyr::pivot_wider(filter(paired,model!="full") |>
  select(target,repeat_id,weighting,metric,model,delta),names_from=model,values_from=delta)
direction <- wide |> group_by(target,weighting,metric) |>
  summarise(mean_delta_MDNB_minus_BCF=mean(drop_MDNB-drop_BCF),
            MDNB_loss_larger=sum(drop_MDNB>drop_BCF),BCF_loss_larger=sum(drop_BCF>drop_MDNB),
            ties=sum(drop_MDNB==drop_BCF),.groups="drop")
readr::write_csv(paired,file.path(out,"paired_metrics.csv"))
readr::write_csv(summary_table,file.path(out,"summary.csv"))
readr::write_csv(direction,file.path(out,"direction_by_metric.csv"))
message("Saved to ",out)
