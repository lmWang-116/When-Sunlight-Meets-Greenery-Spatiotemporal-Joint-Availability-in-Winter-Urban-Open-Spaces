# Post-processing only: reads saved CSV; no model loading, fitting, or SHAP recalculation.
# Cells: true-cluster area fractions, NOT predicted labels or raw point counts.
# Each label directory explains a class margin; both true clusters appear in each plot.
# Reuse original representative repeat and area-weighted GAM curve/interval exactly.
INPUT_ROOT <- ""
GLOBAL_ROOT <- ""
RESPONSES <- c("S","G","C_multiply","D_z")
IMPORTANCE_HEIGHT <- 3.2
GLOBAL_ROW_HEIGHT <- 3.0 # shorter global dependence panels
OUTPUT_ROOT <- getOption("shap_colors.output",paste0(INPUT_ROOT,"_SHAP_combined_points_and_bins"))
TOP_N <- 6L
NCOL <- 3L
FIG_WIDTH <- 12
ROW_HEIGHT <- 3.5
FONT_SIZE <- 13
POINT_SIZE <- 0.45
POINT_ALPHA <- 0.30
COLORBAR_WIDTH_CM <- 9
BINS_X <- 40L
BINS_Y <- 35L
SUPPORT_QUANTILE <- 0.90 # within-panel occupied-cell area reference for opacity
MIN_ALPHA <- 0.08
SHOW_RIBBON <- FALSE # keep off to avoid tinting area-share colors
COLORS <- c("1"="#D55E00","2"="#009E73")
LABELS <- c("1"="Cluster 1","2"="Cluster 2")
LINE_COLOR <- "#333333"  # neutral line avoids confusion with orange Cluster 1 points
RIBBON_COLOR <- "#BDBDBD"
PLOT_Q_LOW <- 0.005   # fallback for variables without saved smooth curve
PLOT_Q_HIGH <- 0.995
OVERWRITE <- FALSE
X_LABELS <- c(building_cover="BCF (0-1)",building_h_mean="MBH (m)",
  canopy_h_mean="MCH (m)",evergreen_cover="ECF (0-1)",deciduous_cover="DCF (0-1)",
  adb_m="MDNB (m)",adt_m="MDNTC (m)",eos_mean_doy="EOS (DOY)")

read_table <- function(path) as.data.frame(readr::read_csv(path,show_col_types=FALSE))
require_cols <- function(d,cols,path) {
  if (!all(cols %in% names(d))) stop("Missing columns in ",path,": ",paste(setdiff(cols,names(d)),collapse=", "))
}
zero_roots <- function(x,y) {
  i <- which(head(y,-1)*tail(y,-1)<0)
  unique(c(x[y==0],x[i]-y[i]*(x[i+1]-x[i])/(y[i+1]-y[i])))
}
# Actual area share, without normalizing each cluster to equal total area.
# Empty cells are absent (white); opacity indicates area support within each panel.
make_area_bins <- function(d) {
  if (!nrow(d)) return(data.frame())
  edges <- function(z,n) {
    r <- range(z)
    if (r[1]==r[2]) r <- r+c(-.5,.5)*max(1,abs(r[1])*.02)
    seq(r[1],r[2],length.out=n+1L)
  }
  bx <- edges(d$x,BINS_X); by <- edges(d$shap,BINS_Y)
  ix <- cut(d$x,bx,include.lowest=TRUE,labels=FALSE)
  iy <- cut(d$shap,by,include.lowest=TRUE,labels=FALSE)
  cells <- stats::aggregate(
    data.frame(area_m2=d$area_m2,cluster1_area_m2=ifelse(d$cluster=="1",d$area_m2,0),
               n_samples=rep(1L,nrow(d))),
    by=list(ix=ix,iy=iy),FUN=sum)
  cells$cluster2_area_m2 <- cells$area_m2-cells$cluster1_area_m2
  cells$cluster1_fraction <- cells$cluster1_area_m2/cells$area_m2
  ref <- as.numeric(quantile(cells$area_m2,SUPPORT_QUANTILE,names=FALSE))
  cells$opacity <- pmax(MIN_ALPHA,sqrt(pmin(cells$area_m2/ref,1)))
  cells$xmin <- bx[cells$ix]; cells$xmax <- bx[cells$ix+1L]
  cells$ymin <- by[cells$iy]; cells$ymax <- by[cells$iy+1L]
  cells$opacity_reference_area_m2 <- ref
  cells
}

# Keep nested panel widths independent of the spanning importance bar.
importance_plot <- function(ranking) {
  ranking <- ranking[order(-ranking$mean_abs_SHAP_mean),,drop=FALSE]
  labs <- vapply(as.character(ranking$Feature),function(v) {
    if(v %in% names(X_LABELS)) strsplit(unname(X_LABELS[v])," (",fixed=TRUE)[[1]][1] else v
  },character(1))
  ranking$display <- factor(labs,levels=rev(labs))
  p <- ggplot2::ggplot(ranking,ggplot2::aes(x=display,y=mean_abs_SHAP_mean))+
    ggplot2::geom_col(fill="#2C7FB8",width=.7)+
    ggplot2::scale_y_continuous(limits=c(0,NA),expand=ggplot2::expansion(mult=c(0,.05)))+
    ggplot2::coord_flip()+ggplot2::labs(x=NULL,y="Mean absolute SHAP value")+
    ggplot2::theme_bw(base_size=FONT_SIZE) +
    ggplot2::theme(
      text         = ggplot2::element_text(color="black"),
      axis.title   = ggplot2::element_text(color="black"),
      axis.text    = ggplot2::element_text(color="black"),
      legend.title = ggplot2::element_text(color="black"),
      legend.text  = ggplot2::element_text(color="black"),
      strip.text   = ggplot2::element_text(color="black"),
      plot.title   = ggplot2::element_text(color="black")
    )+
    ggplot2::theme(panel.grid.minor=ggplot2::element_blank())
  if("mean_abs_SHAP_sd" %in% names(ranking)) {
    err <- ranking[is.finite(ranking$mean_abs_SHAP_sd),,drop=FALSE]
    p <- p+ggplot2::geom_errorbar(data=err,ggplot2::aes(
      ymin=pmax(0,mean_abs_SHAP_mean-mean_abs_SHAP_sd),
      ymax=mean_abs_SHAP_mean+mean_abs_SHAP_sd),width=.2)
  }
  p
}
stack_importance <- function(bar,panels,dep_height) {
  patchwork::wrap_plots(
    patchwork::wrap_elements(full=ggplot2::ggplotGrob(bar)),
    patchwork::wrap_elements(full=patchwork::patchworkGrob(panels)),
    ncol=1,heights=c(IMPORTANCE_HEIGHT,dep_height))
}

main <- function() {
  packages <- c("readr","ggplot2","patchwork")
  missing <- packages[!vapply(packages,requireNamespace,logical(1),quietly=TRUE)]
  if (length(missing)) stop("Install packages: ",paste(missing,collapse=", "))
  # Reject identical or nested output to guarantee original plot tree is untouched.
  input <- tolower(normalizePath(INPUT_ROOT,winslash="/",mustWork=TRUE))
  output <- tolower(normalizePath(OUTPUT_ROOT,winslash="/",mustWork=FALSE))
  if (input==output || startsWith(paste0(output,"/"),paste0(input,"/")))
    stop("OUTPUT_ROOT must be separate from INPUT_ROOT")
  stopifnot(BINS_X>=2,BINS_Y>=2,BINS_X==as.integer(BINS_X),BINS_Y==as.integer(BINS_Y),
            SUPPORT_QUANTILE>0,SUPPORT_QUANTILE<=1,MIN_ALPHA>=0,MIN_ALPHA<=1)
  mapping <- read_table(file.path(INPUT_ROOT,"cluster_label_mapping.csv"))
  require_cols(mapping,c("cluster","label_id","display_name"),"label mapping")
  mapping$cluster <- as.character(mapping$cluster)
  if (!setequal(mapping$cluster,c("1","2"))) stop("Area-share plot requires exactly clusters 1 and 2")
  blocks <- list.dirs(INPUT_ROOT,recursive=FALSE,full.names=TRUE)
  blocks <- blocks[grepl("^block_[0-9]+$",basename(blocks))]
  if (!length(blocks)) stop("No block directories found")
  if (!OVERWRITE && dir.exists(OUTPUT_ROOT) && length(list.files(OUTPUT_ROOT,all.files=TRUE,no..=TRUE)))
    stop("Output directory is not empty; choose a new OUTPUT_ROOT or set OVERWRITE=TRUE")
  dir.create(OUTPUT_ROOT,recursive=TRUE,showWarnings=FALSE)
  audit <- list()
  # Normalize saved interfaces into jobs; no refitting or SHAP recalculation.
  jobs <- list()
  for (bd in blocks) {
    repfile <- file.path(bd,"representative_repeat.csv")
    impfile <- file.path(bd,"SHAP_importance_mean_sd.csv")
    if (!file.exists(repfile) || !file.exists(impfile)) {
      warning("Skipping incomplete classification block: ",bd); next
    }
    rid <- read_table(repfile)$representative_repeat
    if(length(rid)!=1L || is.na(rid)) stop("Invalid representative repeat: ",repfile)
    imp <- read_table(impfile)
    for(j in seq_len(nrow(mapping))) jobs[[length(jobs)+1L]] <- list(
      bd=bd,rid=rid,id=mapping$label_id[j],explained=mapping$cluster[j],kind="classification",
      response=NA_character_,ranking=imp[as.character(imp$cluster)==mapping$cluster[j],,drop=FALSE],
      pointfile=file.path(bd,sprintf("repeat_%02d",rid),paste0("SHAP_test_label_",mapping$label_id[j],".csv")),
      smoothfile=file.path(bd,paste0("label_",mapping$label_id[j]),"SHAP_smooth.csv"))
  }
  if(dir.exists(GLOBAL_ROOT)) {
    gi <- tolower(normalizePath(GLOBAL_ROOT,winslash="/",mustWork=TRUE))
    if(output==gi || startsWith(paste0(output,"/"),paste0(gi,"/")))
      stop("OUTPUT_ROOT must be separate from GLOBAL_ROOT")
    gb <- list.dirs(GLOBAL_ROOT,recursive=FALSE,full.names=TRUE)
    for(bd in gb[grepl("^block_[0-9]+$",basename(gb))]) for(resp in RESPONSES) {
      folder <- file.path(bd,resp)
      repfile <- file.path(folder,paste0("representative_repeat_info_",resp,".csv"))
      impfile <- file.path(folder,paste0("xgb_SHAP_importance_mean_sd_",resp,".csv"))
      if(!file.exists(repfile) || !file.exists(impfile)) {
        warning("Skipping incomplete global output: ",folder); next
      }
      rid <- read_table(repfile)$repeat_id
      if(length(rid)!=1L || is.na(rid)) stop("Invalid representative repeat: ",repfile)
      jobs[[length(jobs)+1L]] <- list(bd=bd,rid=rid,id=NA_integer_,explained=NA_character_,
        kind="global",response=resp,ranking=read_table(impfile),
        pointfile=file.path(folder,paste0("shap_",rid,".csv")),
        smoothfile=file.path(folder,paste0("SHAP_dependence_testset_smooth_",resp,".csv")))
    }
  } else warning("Global input folder not found: ",GLOBAL_ROOT)
  for(job in jobs) {
      bd <- job$bd; rid <- job$rid; id <- job$id; explained <- job$explained
      pointfile <- job$pointfile; smoothfile <- job$smoothfile
      is_global <- job$kind=="global"
      y_title <- if(is_global) "SHAP value" else "SHAP (class margin)"
      points <- read_table(pointfile)
      require_cols(points,c("cluster","area_m2"),pointfile)
      if(!is_global) require_cols(points,c("sample_id","explained_cluster"),pointfile)
      points$cluster <- as.character(points$cluster)
      if ((!is_global && !all(as.character(points$explained_cluster)==explained)) || anyNA(points$cluster) ||
          !all(points$cluster %in% names(COLORS))) stop("Inconsistent cluster labels: ",pointfile)
      if (any(!is.finite(points$area_m2)) || any(points$area_m2<=0)) stop("Invalid sample area: ",pointfile)
      smooth <- if(file.exists(smoothfile)) read_table(smoothfile) else data.frame()
      if(is_global && nrow(smooth)) {
        require_cols(smooth,c("variable","x_raw","fit","ci_lower","ci_upper"),smoothfile)
        smooth$x <- smooth$x_raw; smooth$lower <- smooth$ci_lower; smooth$upper <- smooth$ci_upper
      }
      ranking <- job$ranking
      require_cols(ranking,c("Feature","mean_abs_SHAP_mean"),"importance summary")
      ranking <- ranking[order(-ranking$mean_abs_SHAP_mean),]
      vars <- head(ranking$Feature,TOP_N)
      if (!length(vars)) stop("No importance ranking for ",explained)
      plots <- list(); scatter_plots <- list(); bin_tables <- list()
      for (v in vars) {
        require_cols(points,c(v,paste0("SHAP_",v)),pointfile)
        d <- data.frame(x=points[[v]],shap=points[[paste0("SHAP_",v)]],cluster=points$cluster,area_m2=points$area_m2)
        valid <- is.finite(d$x)&is.finite(d$shap)
        d <- d[valid,,drop=FALSE]
        curve <- if(nrow(smooth)) smooth[smooth$variable==v,,drop=FALSE] else data.frame()
        if (nrow(curve)) {
          require_cols(curve,c("x","fit","lower","upper"),smoothfile)
          curve <- curve[order(curve$x),]
          bounds <- range(curve$x)
        } else bounds <- if(nrow(d)) quantile(d$x,c(PLOT_Q_LOW,PLOT_Q_HIGH),names=FALSE) else c(0,1)
        d <- d[d$x>=bounds[1]&d$x<=bounds[2],,drop=FALSE]
        cells <- if(is_global) data.frame() else make_area_bins(d)
        if(nrow(cells)) bin_tables[[v]] <- data.frame(variable=v,cells)
        p <- ggplot2::ggplot()+ggplot2::theme_bw(base_size=FONT_SIZE) +
          ggplot2::theme(
            text         = ggplot2::element_text(color="black"),
            axis.title   = ggplot2::element_text(color="black"),
            axis.text    = ggplot2::element_text(color="black"),
            legend.title = ggplot2::element_text(color="black"),
            legend.text  = ggplot2::element_text(color="black"),
            strip.text   = ggplot2::element_text(color="black"),
            plot.title   = ggplot2::element_text(color="black")
          )
        if(nrow(cells)) p <- p+ggplot2::geom_rect(data=cells,
          ggplot2::aes(xmin=xmin,xmax=xmax,ymin=ymin,ymax=ymax,
                       fill=cluster1_fraction,alpha=opacity),color=NA)
        if(SHOW_RIBBON && nrow(curve)) p <- p+ggplot2::geom_ribbon(data=curve,
          ggplot2::aes(x=x,ymin=lower,ymax=upper),fill=RIBBON_COLOR,alpha=.15)
        p <- p+ggplot2::scale_alpha_identity(guide="none")+
          ggplot2::geom_hline(yintercept=0,linetype=2,color="grey45")+
          ggplot2::scale_fill_gradient2(low=unname(COLORS["2"]),mid="#E5E5E5",
            high=unname(COLORS["1"]),midpoint=.5,limits=c(0,1),
            breaks=c(0,.25,.5,.75,1),labels=c("0%","25%","50%","75%","100%"),
            name="Cluster 1 area share (green: C2; orange: C1)")+
          ggplot2::guides(fill=ggplot2::guide_colorbar(direction="horizontal",
            title.position="top",title.hjust=.5,label.position="bottom",
            barwidth=grid::unit(COLORBAR_WIDTH_CM,"cm"),barheight=grid::unit(.45,"cm")))+
          ggplot2::labs(x=if(v %in% names(X_LABELS)) unname(X_LABELS[v]) else v,
                        y=y_title)+
          ggplot2::theme(panel.grid.minor=ggplot2::element_blank())
        if(nrow(curve)) {
          p <- p+ggplot2::geom_line(data=curve,ggplot2::aes(x=x,y=fit),color=LINE_COLOR,linewidth=.8)
          roots <- zero_roots(curve$x,curve$fit)
          if(length(roots)) p <- p+ggplot2::geom_vline(xintercept=roots,linetype=2,color="grey45")
        }
        if(!nrow(d)) p <- p+ggplot2::annotate("text",x=0,y=0,label="No observed values")
        if(!is_global) plots[[v]] <- p
        # Same rows/representative model/curve as bins, but true-label colored points.
        set.seed(42)
        scattered <- if(nrow(d)) d[sample.int(nrow(d)),,drop=FALSE] else d
        scattered$cluster <- factor(scattered$cluster,levels=names(COLORS))
        ps <- ggplot2::ggplot()+ggplot2::theme_bw(base_size=FONT_SIZE) +
          ggplot2::theme(
            text         = ggplot2::element_text(color="black"),
            axis.title   = ggplot2::element_text(color="black"),
            axis.text    = ggplot2::element_text(color="black"),
            legend.title = ggplot2::element_text(color="black"),
            legend.text  = ggplot2::element_text(color="black"),
            strip.text   = ggplot2::element_text(color="black"),
            plot.title   = ggplot2::element_text(color="black")
          )
        if(SHOW_RIBBON && nrow(curve)) ps <- ps+ggplot2::geom_ribbon(data=curve,
          ggplot2::aes(x=x,ymin=lower,ymax=upper),fill=RIBBON_COLOR,alpha=.15)
        ps <- ps+ggplot2::geom_point(data=scattered,
            ggplot2::aes(x=x,y=shap,color=cluster),size=POINT_SIZE,alpha=POINT_ALPHA)+
          ggplot2::geom_hline(yintercept=0,linetype=2,color="grey45")+
          ggplot2::scale_color_manual(values=COLORS,breaks=names(COLORS),
            labels=LABELS,drop=FALSE,name="True cluster")+
          ggplot2::guides(color=ggplot2::guide_legend(override.aes=list(alpha=1,size=2)))+
          ggplot2::labs(x=if(v %in% names(X_LABELS)) unname(X_LABELS[v]) else v,
                        y=y_title)+
          ggplot2::theme(panel.grid.minor=ggplot2::element_blank())
        if(nrow(curve)) {
          ps <- ps+ggplot2::geom_line(data=curve,ggplot2::aes(x=x,y=fit),
                                    color=LINE_COLOR,linewidth=.8)
          roots <- zero_roots(curve$x,curve$fit)
          if(length(roots)) ps <- ps+ggplot2::geom_vline(xintercept=roots,linetype=2,color="grey45")
        }
        if(!nrow(d)) ps <- ps+ggplot2::annotate("text",x=0,y=0,label="No observed values")
        if(is_global) {
          # Original global palette: PI, CI, blue points, red curve. No cluster legend.
          ps <- ggplot2::ggplot()+ggplot2::theme_bw(base_size=FONT_SIZE) +
            ggplot2::theme(
              text         = ggplot2::element_text(color="black"),
              axis.title   = ggplot2::element_text(color="black"),
              axis.text    = ggplot2::element_text(color="black"),
              legend.title = ggplot2::element_text(color="black"),
              legend.text  = ggplot2::element_text(color="black"),
              strip.text   = ggplot2::element_text(color="black"),
              plot.title   = ggplot2::element_text(color="black")
            )
          if(nrow(curve)) {
            if(all(c("pi_lower","pi_upper") %in% names(curve)))
              ps <- ps+ggplot2::geom_ribbon(data=curve,
                ggplot2::aes(x=x,ymin=pi_lower,ymax=pi_upper),fill="#FFAAAA",alpha=.3)
            ps <- ps+ggplot2::geom_ribbon(data=curve,
              ggplot2::aes(x=x,ymin=lower,ymax=upper),fill="#FF6699",alpha=.5)
          }
          ps <- ps+ggplot2::geom_point(data=d,ggplot2::aes(x=x,y=shap),
            color="#2C7FB8",alpha=.25,size=.3)+
            ggplot2::geom_hline(yintercept=0,linetype=2,color="grey45")+
            ggplot2::labs(x=if(v %in% names(X_LABELS)) unname(X_LABELS[v]) else v,
                          y="SHAP value")+
            ggplot2::theme(panel.grid.minor=ggplot2::element_blank(),legend.position="none")
          if(nrow(curve)) {
            ps <- ps+ggplot2::geom_line(data=curve,ggplot2::aes(x=x,y=fit),
              color="#CC2200",linewidth=.8)
            roots <- zero_roots(curve$x,curve$fit)
            if(length(roots)) ps <- ps+ggplot2::geom_vline(xintercept=roots,linetype=2,color="grey45")
          }
          if(!nrow(d)) ps <- ps+ggplot2::annotate("text",x=0,y=0,label="No observed values")
        }
        scatter_plots[[v]] <- ps
        audit[[length(audit)+1L]] <- data.frame(model=job$kind,response=job$response,block=basename(bd),label_id=id,
          explained_cluster=explained,representative_repeat=rid,variable=v,
          n_total=nrow(points),n_valid=sum(valid),n_plotted=nrow(d),
          n_cluster1=sum(d$cluster=="1"),n_cluster2=sum(d$cluster=="2"),
          occupied_cells=nrow(cells),plotted_area_m2=sum(d$area_m2),
          saved_curve_reused=nrow(curve)>0,point_source=pointfile)
      }
      combined <- if(!is_global) patchwork::wrap_plots(plots,ncol=NCOL,guides="collect") &
        ggplot2::theme(legend.position="bottom")
      dest <- if(is_global) file.path(OUTPUT_ROOT,"global",basename(bd),job$response) else
        file.path(OUTPUT_ROOT,basename(bd),paste0("label_",id))
      dir.create(dest,recursive=TRUE,showWarnings=FALSE)
      if(length(bin_tables)) readr::write_csv(do.call(rbind,bin_tables),file.path(dest,"area_share_bins.csv"))
      scatter_combined <- patchwork::wrap_plots(scatter_plots,ncol=NCOL,guides="collect") &
        ggplot2::theme(legend.position="bottom")
      dep_height <- (if(is_global) GLOBAL_ROW_HEIGHT else ROW_HEIGHT)*ceiling(length(scatter_plots)/NCOL)+.65
      bar <- importance_plot(ranking)
      readr::write_csv(ranking,file.path(dest,"SHAP_importance_ranked.csv"))
      figures <- if(is_global) list(
        SHAP_importance_ranked=bar,
        SHAP_importance_plus_top6=stack_importance(bar,scatter_combined,dep_height),
        SHAP_dependence_top6=scatter_combined
      ) else list(SHAP_importance_ranked=bar,
                      SHAP_importance_plus_top6_cluster_area_share=stack_importance(bar,combined,dep_height),
                      SHAP_importance_plus_top6_true_cluster_points=stack_importance(bar,scatter_combined,dep_height),SHAP_dependence_top6_cluster_area_share=combined,
                      SHAP_dependence_top6_true_cluster_points=scatter_combined)
      for (filename in names(figures)) {
        stem <- file.path(dest,filename)
        fig_height <- if(filename=="SHAP_importance_ranked") IMPORTANCE_HEIGHT else
          if(startsWith(filename,"SHAP_importance_plus")) IMPORTANCE_HEIGHT+dep_height else dep_height
        ggplot2::ggsave(paste0(stem,".png"),figures[[filename]],width=FIG_WIDTH,
                        height=fig_height,dpi=300,bg="white")
        ggplot2::ggsave(paste0(stem,".pdf"),figures[[filename]],width=FIG_WIDTH,
                        height=fig_height,device=grDevices::cairo_pdf,bg="white")
      }
      message("Saved ",dest)
  }
  if(!length(audit)) stop("No completed outputs available to plot")
  readr::write_csv(do.call(rbind,audit),file.path(OUTPUT_ROOT,"plot_audit.csv"))
  readr::write_csv(mapping,file.path(OUTPUT_ROOT,"cluster_label_mapping.csv"))
}
if(!isTRUE(getOption("shap_colors.skip_main",FALSE))) main()
