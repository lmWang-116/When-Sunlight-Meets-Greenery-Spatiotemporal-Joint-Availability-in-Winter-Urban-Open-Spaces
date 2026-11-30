# 08 predictors: seven morphology variables + EOS. No PCA/XGBoost rerun.
# All shared samples (not only the test set). Each cluster density integrates to 1.
# Weights=area_m2, consistent with model evaluation; no class compensation.
# EOS missing values excluded only from EOS statistics, never other panels.
ROOT <- ""
INPUT <- file.path(ROOT,"clustering/sample_cluster_membership.csv")
OUT_DIR <- getOption("cluster_hist.output",file.path(ROOT,"cluster_morphology_histograms"))
N_BINS <- 35L
FIG_WIDTH <- 15
FIG_HEIGHT <- 12
BASE_SIZE <- 13
FILL_ALPHA <- 0.38
OVERWRITE <- FALSE
FEATURES <- c("building_cover","building_h_mean","canopy_h_mean",
              "evergreen_cover","deciduous_cover","adb_m","adt_m","eos_mean_doy")
X_LABELS <- c(building_cover="BCF (0-1)",building_h_mean="MBH (m)",
              canopy_h_mean="MCH (m)",evergreen_cover="ECF (0-1)",
              deciduous_cover="DCF (0-1)",adb_m="MDNB (m)",adt_m="MDNTC (m)",
              eos_mean_doy="EOS (DOY)")
# Same displayed cluster IDs and palette as 03 PCA clustering notebook.
CLUSTER_COLORS <- c("1"="#D55E00","2"="#009E73")
CLUSTER_LABELS <- c("1"="Cluster 1","2"="Cluster 2")

weighted_quantile <- function(x,w,p) {
  o <- order(x); x <- x[o]; w <- w[o]
  cumulative <- cumsum(w)/sum(w)
  vapply(p,function(q) x[which(cumulative>=q)[1L]],numeric(1))
}

main <- function() {
  packages <- c("readr","ggplot2","patchwork")
  missing <- packages[!vapply(packages,requireNamespace,logical(1),quietly=TRUE)]
  if (length(missing)) stop("Install packages first: ",paste(missing,collapse=", "))
  dat <- as.data.frame(readr::read_csv(INPUT,show_col_types=FALSE))
  required <- c("sample_id","cluster","area_m2",FEATURES)
  if (!all(required %in% names(dat))) stop("Missing columns: ",paste(setdiff(required,names(dat)),collapse=", "))
  if (anyNA(dat$sample_id) || anyDuplicated(dat$sample_id) || anyNA(dat$cluster) ||
      any(!is.finite(dat$area_m2)) || any(dat$area_m2<=0)) stop("Invalid sample IDs, clusters or area")
  dat$cluster <- as.character(dat$cluster)
  if (!setequal(unique(dat$cluster),c("1","2"))) stop("This plot expects Cluster 1 and Cluster 2")
  stopifnot(N_BINS>=2L)
  dir.create(OUT_DIR,recursive=TRUE,showWarnings=FALSE)
  outputs <- file.path(OUT_DIR,c("cluster_morphology_8_histograms.png",
    "cluster_morphology_8_histograms.pdf","cluster_morphology_summary.csv",
    "cluster_morphology_histogram_bins.csv"))
  if (!OVERWRITE && any(file.exists(outputs))) stop("Outputs already exist; change OUT_DIR or set OVERWRITE=TRUE")
  plots <- list(); summaries <- list(); bin_tables <- list()
  for (i in seq_along(FEATURES)) {
    v <- FEATURES[i]
    x <- dat[[v]]
    if (!is.numeric(x) && !all(is.na(x))) stop("Nonnumeric predictor: ",v)
    x <- as.numeric(x)
    if (any(is.infinite(x))) stop("Infinite predictor: ",v)
    valid <- is.finite(x)
    # Full observed range: no quantile clipping, including zero-valued samples.
    if (any(valid)) {
      bounds <- range(x[valid])
      if (bounds[1]==bounds[2]) bounds <- bounds+c(-0.5,0.5)*max(1,abs(bounds[1])*0.02)
      breaks <- seq(bounds[1],bounds[2],length.out=N_BINS+1L)
    } else breaks <- seq(0,1,length.out=N_BINS+1L)
    panels <- list(); medians <- list()
    for (j in seq_along(CLUSTER_COLORS)) {
      k <- names(CLUSTER_COLORS)[j]; group <- dat$cluster==k; ok <- group & valid
      a_total <- sum(dat$area_m2[group]); a_valid <- sum(dat$area_m2[ok])
      stats <- rep(NA_real_,3)
      if (any(ok)) stats <- weighted_quantile(x[ok],dat$area_m2[ok],c(.25,.5,.75))
      summaries[[length(summaries)+1L]] <- data.frame(variable=v,cluster=k,
        n_total=sum(group),n_valid=sum(ok),n_missing=sum(group & !valid),
        total_area_m2=a_total,valid_sample_area_m2=a_valid,
        valid_sample_area_fraction=a_valid/a_total,
        weighted_mean=if(any(ok)) weighted.mean(x[ok],dat$area_m2[ok]) else NA_real_,
        weighted_q25=stats[1],weighted_median=stats[2],weighted_q75=stats[3])
      heights <- numeric(N_BINS)
      if (any(ok)) {
        # include.lowest ensures both endpoints are included exactly once.
        bins <- cut(x[ok],breaks=breaks,include.lowest=TRUE,labels=FALSE)
        mass <- tapply(dat$area_m2[ok],bins,sum)
        heights[as.integer(names(mass))] <- as.numeric(mass)/a_valid/diff(breaks)[as.integer(names(mass))]
        stopifnot(abs(sum(heights*diff(breaks))-1)<1e-8)
      }
      b <- data.frame(variable=v,cluster=k,xmin=head(breaks,-1),xmax=tail(breaks,-1),
                      density=if(any(ok)) heights else NA_real_)
      panels[[j]] <- b; bin_tables[[length(bin_tables)+1L]] <- b
      medians[[j]] <- data.frame(cluster=k,median=stats[2],
        label=if(is.finite(stats[2])) sprintf("%s median = %.2f",CLUSTER_LABELS[k],stats[2]) else
          paste(CLUSTER_LABELS[k],": no valid values"))
    }
    h <- do.call(rbind,panels); m <- do.call(rbind,medians)
    peak <- if(any(is.finite(h$density))) max(h$density,na.rm=TRUE) else 1
    if (peak<=0) peak <- 1
    # Two fixed annotation rows avoid overlapping labels when medians are close.
    m$label_x <- breaks[1]+0.03*diff(range(breaks))
    m$label_y <- peak*c(1.24,1.12)
    p <- ggplot2::ggplot(h,ggplot2::aes(fill=cluster,color=cluster))+
      ggplot2::geom_rect(ggplot2::aes(xmin=xmin,xmax=xmax,ymin=0,ymax=density),
                        alpha=FILL_ALPHA,linewidth=0.18,na.rm=TRUE)+
      ggplot2::geom_vline(data=m[is.finite(m$median),,drop=FALSE],
                         ggplot2::aes(xintercept=median,color=cluster),
                         linetype="dashed",linewidth=0.7,show.legend=FALSE)+
      ggplot2::geom_text(data=m,ggplot2::aes(x=label_x,y=label_y,label=label,color=cluster),
                        inherit.aes=FALSE,hjust=0,size=3.4,show.legend=FALSE)+
      ggplot2::scale_fill_manual(values=CLUSTER_COLORS,breaks=names(CLUSTER_COLORS),
                                 labels=CLUSTER_LABELS,name=NULL,drop=FALSE)+
      ggplot2::scale_color_manual(values=CLUSTER_COLORS,breaks=names(CLUSTER_COLORS),
                                  labels=CLUSTER_LABELS,name=NULL,drop=FALSE)+
      ggplot2::scale_x_continuous(expand=ggplot2::expansion(mult=c(.01,.01)))+
      ggplot2::scale_y_continuous(limits=c(0,peak*1.34),expand=ggplot2::expansion(mult=c(0,0)))+
      ggplot2::labs(x=unname(X_LABELS[v]),y="Probability density",title=paste0("(",letters[i],")"))+
      ggplot2::theme_bw(base_size=BASE_SIZE)+
      ggplot2::theme(panel.grid.minor=ggplot2::element_blank(),
                     plot.title=ggplot2::element_text(size=BASE_SIZE,hjust=0),
                     axis.title=ggplot2::element_text(size=BASE_SIZE),
                     axis.text=ggplot2::element_text(size=BASE_SIZE-1))
    plots[[i]] <- p
  }
  plots[[9]] <- patchwork::plot_spacer()
  combined <- patchwork::wrap_plots(plots,ncol=3,nrow=3,guides="collect") &
    ggplot2::theme(legend.position="bottom")
  ggplot2::ggsave(outputs[1],combined,width=FIG_WIDTH,height=FIG_HEIGHT,dpi=300,bg="white")
  ggplot2::ggsave(outputs[2],combined,width=FIG_WIDTH,height=FIG_HEIGHT,
                 device=grDevices::cairo_pdf,bg="white")
  readr::write_csv(do.call(rbind,summaries),outputs[3],na="")
  readr::write_csv(do.call(rbind,bin_tables),outputs[4],na="")
  message("Saved: ",OUT_DIR)
}
if (!isTRUE(getOption("cluster_hist.skip_main",FALSE))) main()
