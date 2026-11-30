# -*- coding: utf-8 -*-
"""Shared 200-m grid x original class samples.
Local morphology uses a 200-m radius disk; no horizon or DEM.
Study mask defines focal pixels; class raster can have a larger aligned extent.
PCA active features, morphology and responses use the same valid focal pixels.
Supplementary undefined correlations have explicit valid counts.
"""
from __future__ import annotations
import json
from pathlib import Path
from collections import defaultdict
import os
import time
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from scipy.ndimage import distance_transform_edt
from scipy.signal import fftconvolve

# --- Config, preserve source inputs of morphology_100m_parallel.py ---
PATH = {
    'eos': "",
    'open': "",
    'class': "",
    'building': "",
    'canopy': "",
    'vegetation': "",
    'S': "",
    'G': "",
    'C_multiply': "",
    'D_z': "",
}
OUT = Path("")
# Reuse existing expensive morphology caches; write new sample outputs separately.
CACHE = Path("") / '_cache'
CLASSES = (1,2,3,4,5,6,8,11,13)
GRID_M = 200
RADIUS_M = 100
TILE = 1024                         # technical I/O tile, NOT the 100-m sample grid
PROGRESS_EVERY_TILES = 5           # report completed / total tiles and ETA; set 1 for every tile
MIN_JOINT_VALID_PIXELS = 1        # keep the source's permissive sample rule
# The original source has no artificial upper cap for distances.
# Cache distance surfaces across the full buffered raster for exact distances.

FEATURES = ('building_cover','building_h_mean','canopy_h_mean',
            'evergreen_cover','deciduous_cover','adb_m',
            'adt_m')
RESPONSES = ('S','G','C_multiply','D_z')
PCA_DIR = Path("")
PCA_FEATURES = tuple(f'{v}_{stat}' for v in ('S','G','CoG','D') for stat in ('mean','sd')) + ('Freq_HH','Freq_LH','Freq_HL','Freq_LL','SG_corr','SG_diff_corr')
# Only active PCA features restrict common support; undefined supplementary correlations retain NaN.
PCA_ACTIVE = ('S_mean','G_mean','CoG_mean','D_mean','S_sd','G_sd','CoG_sd','D_sd','SG_corr')



def aligned_offset(base, src):
    """Return integer row/col offset: base(0,0) corresponds to src(row0,col0)."""
    if src.crs != base.crs or abs(src.res[0]-2)>1e-7 or abs(src.res[1]-2)>1e-7:
        raise ValueError(f'CRS/resolution mismatch: {src.name}')
    if any(abs(x)>1e-8 for x in (base.transform.b,base.transform.d,src.transform.b,src.transform.d)):
        raise ValueError('Rotated grids are unsupported')
    dx=(base.transform.c-src.transform.c)/2.0
    dy=(src.transform.f-base.transform.f)/2.0
    if abs(dx-round(dx))>1e-5 or abs(dy-round(dy))>1e-5:
        raise ValueError(f'2-m grid origin misaligned: {src.name}')
    return (int(round(dy)),int(round(dx)))


def read_window(ds, row, col, h, w, offset=(0,0)):
    rr,cc=offset
    arr=ds.read(1,window=Window(int(col+cc),int(row+rr),int(w),int(h)),
                boundless=not isinstance(ds, WarpedVRT),masked=True).astype('float32').filled(np.nan)
    arr[~np.isfinite(arr)] = np.nan
    return arr


def copy_full_to_npy(src, name):
    CACHE.mkdir(parents=True,exist_ok=True)
    p=CACHE/(name+'.npy')
    metadata=CACHE/(name+'.json')
    sig=dict(path=str(Path(src.name).resolve()),shape=[src.height,src.width],
             mtime=Path(src.name).stat().st_mtime,transform=tuple(src.transform))
    if p.exists() and metadata.exists() and json.loads(metadata.read_text())==sig:
        return np.load(p,mmap_mode='r')
    
    arr=np.lib.format.open_memmap(p,mode='w+',dtype='float32',shape=(src.height,src.width))
    for row in range(0,src.height,512):
        h=min(512,src.height-row)
        arr[row:row+h,:]=read_window(src,row,0,h,src.width)
    arr.flush(); del arr
    metadata.write_text(json.dumps(sig),encoding='utf-8')
    return np.load(p,mmap_mode='r')


def distance_cache(mask_source, name, source_path):
    """Exact global EDT from full source; large temporary RAM use is expected."""
    p=CACHE/(name+'_dist_m.npy')
    meta=CACHE/(name+'_dist_m.json')
    sig=dict(shape=list(mask_source.shape),positive=int(np.count_nonzero(mask_source)),
             source=str(Path(source_path).resolve()),source_mtime=Path(source_path).stat().st_mtime,
             resolution=2)
    if p.exists() and meta.exists() and json.loads(meta.read_text())==sig:
        return np.load(p,mmap_mode='r')
    if sig['positive']==0: raise ValueError('No target pixels for '+name)
    
    d=distance_transform_edt(~mask_source,sampling=(2.0,2.0))
    arr=np.lib.format.open_memmap(p,mode='w+',dtype='float32',shape=d.shape)
    for i in range(0,d.shape[0],512):
        arr[i:i+512,:]=d[i:i+512,:]
    arr.flush(); del d,arr
    meta.write_text(json.dumps(sig),encoding='utf-8')
    return np.load(p,mmap_mode='r')


def disk_offsets(radius=50,res=2):
    n=int(radius/res)
    dr,dc=np.mgrid[-n:n+1,-n:n+1]
    footprint=((dr*res)**2+(dc*res)**2 <= radius**2).astype('float32')
    return footprint


def conv(a,k):
    return fftconvolve(np.asarray(a,dtype='float32'),k,mode='same').astype('float32')


def local_features(building,canopy,vegetation,footprint):
    """Full neighbourhood coverage required, as in original shape statistics.

    Original height_stats: mean of positive heights, or ZERO when no positives.
    Original species_cover: 0/0 when no trees; undefined when tree class is unknown.
    """
    full=float(footprint.sum())
    validb=np.isfinite(building)
    validc=np.isfinite(canopy)&(canopy>=0)
    b_pos=validb&(building>0)
    c_pos=validc&(canopy>0)
    n_b=conv(b_pos.astype('float32'),footprint)
    n_c=conv(c_pos.astype('float32'),footprint)
    sum_b=conv(np.where(b_pos,building,0),footprint)
    sum_c=conv(np.where(c_pos,canopy,0),footprint)
    complete_b=conv(validb.astype('float32'),footprint)>=full-0.1
    complete_c=conv(validc.astype('float32'),footprint)>=full-0.1
    with np.errstate(divide='ignore',invalid='ignore'):
        bcf=n_b/full
        mbh=np.where(n_b>0.5,sum_b/n_b,0.0)
        mch=np.where(n_c>0.5,sum_c/n_c,0.0)
    bcf=np.where(complete_b,bcf,np.nan)
    mbh=np.where(complete_b,mbh,np.nan)
    mch=np.where(complete_c,mch,np.nan)
    e=(c_pos & (vegetation==1))
    d=(c_pos & (vegetation==2))
    n_e=conv(e.astype('float32'),footprint)
    n_d=conv(d.astype('float32'),footprint)
    n_unknown=conv((c_pos&~np.isin(vegetation,(1,2))).astype('float32'),footprint)
    good_cover=complete_c&(n_unknown<0.1)
    ecf=np.where(good_cover,n_e/full,np.nan)
    dcf=np.where(good_cover,n_d/full,np.nan)
    return (bcf,mbh,mch,ecf,dcf)


def eos_area_terms(src, ref, row, col, h, w):
    """Exact axis-aligned overlap: return sum(EOS * valid area), valid area per 2m pixel.

    EOS is 1-based days since 2020-01-01. No wrapping or date interpolation.
    Source NoData/NaN remains missing. Nonmissing values below 1 are invalid.
    A 2m pixel overlaps at most two 10m rows and two columns, even off-grid.
    """
    if (src.crs != ref.crs or any(abs(v)>1e-8 for v in
        (src.transform.b,src.transform.d,ref.transform.b,ref.transform.d)) or
        not np.allclose(src.res,(10,10)) or not np.allclose(ref.res,(2,2)) or
        src.transform.a<=0 or src.transform.e>=0 or src.count!=1):
        raise ValueError('EOS requires north-up 10m raster in the same CRS as 2m open mask')
    sx,sy=src.res
    left=ref.transform.c+(col+np.arange(w))*2
    top=ref.transform.f-(row+np.arange(h))*2
    c0=np.floor((left-src.transform.c)/sx).astype(int)
    r0=np.floor((src.transform.f-top)/sy).astype(int)
    rmin,cmin=int(r0.min()),int(c0.min())
    vals=src.read(1,window=Window(cmin,rmin,int(c0.max()-cmin+2),int(r0.max()-rmin+2)),
                  boundless=True,masked=True).astype('float64').filled(np.nan)
    if np.any(np.isfinite(vals)&(vals<1)):
        raise ValueError('EOS has nonmissing values <1; check source day/NoData convention')
    numerator=np.zeros((h,w),dtype='float64'); area=np.zeros_like(numerator)
    for dr in (0,1):
        rr=r0+dr; st=src.transform.f-rr*sy
        dy=np.maximum(0,np.minimum(top,st)-np.maximum(top-2,st-sy))
        for dc in (0,1):
            cc=c0+dc; sl=src.transform.c+cc*sx
            dx=np.maximum(0,np.minimum(left+2,sl+sx)-np.maximum(left,sl))
            a=dy[:,None]*dx[None,:]
            v=vals[np.ix_(rr-rmin,cc-cmin)]
            ok=np.isfinite(v)
            area+=np.where(ok,a,0)
            numerator+=np.where(ok,v,0)*a
    return numerator,area


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if not (PCA_DIR.parent/'RASTERS_COMPLETE.json').exists():
        raise ValueError('Run stage 01 to completion first')
    files={k:rasterio.open(v) for k,v in PATH.items()}
    pca_files={v:rasterio.open(PCA_DIR/f'{v}.tif') for v in PCA_FEATURES}
    response_views = {}
    response_metadata = {}
    try:
        ref=files['open'];cat=files['class']
        cat_offset=aligned_offset(ref,cat)
        pca_offsets={v:aligned_offset(ref,ds) for v,ds in pca_files.items()}
        for name in RESPONSES:
            src=files[name]
            if src.count != 1 or src.crs is None or ref.crs is None:
                raise ValueError(name+' requires a CRS and one band')
            same_grid = (src.crs==ref.crs and src.transform==ref.transform and
                         src.shape==ref.shape)
            response_metadata[name] = dict(
                source_crs=str(src.crs), source_resolution=list(src.res),
                source_shape=list(src.shape), source_nodata=src.nodata,
                aligned=not same_grid,
                resampling='none' if same_grid else 'average')
            if same_grid:
                response_views[name] = src
            elif name in ('S','G'):
                # Lazy tile reads: do not allocate a full aligned 2-m raster.
                response_views[name] = WarpedVRT(
                    src, crs=ref.crs, transform=ref.transform,
                    width=ref.width, height=ref.height,
                    resampling=Resampling.average, dtype='float32', nodata=np.nan)
                
                
            else:
                raise ValueError(name+' does not align with 2-m open-space grid')
            
        off={k:aligned_offset(ref,files[k]) for k in ('building','canopy','vegetation')}
        building=copy_full_to_npy(files['building'],'building')
        # Exact nearest building/canopy distances; store and reuse global EDT caches.
        dist_build=distance_cache(np.isfinite(building)&(building>0),'building',PATH['building'])
        canopy=copy_full_to_npy(files['canopy'],'canopy')
        dist_canopy=distance_cache(np.isfinite(canopy)&(canopy>0),'canopy',PATH['canopy'])
        # Release huge source cache mappings not needed for each focal local window.
        del canopy
        disk=disk_offsets(RADIUS_M,2)
        halo=RADIUS_M//2
        # each group record: [count, sums of FEATURES, sums of RESPONSES]
        sums=defaultdict(lambda:np.zeros(1+len(FEATURES)+len(RESPONSES)+2*len(PCA_FEATURES)+2,dtype='float64'))
        count_scanned=0
        total_tiles=((ref.height+TILE-1)//TILE)*((ref.width+TILE-1)//TILE)
        tile_done=0
        tile_with_targets=0
        started=time.monotonic()
        for row in range(0,ref.height,TILE):
            h=min(TILE,ref.height-row)
            for col in range(0,ref.width,TILE):
                w=min(TILE,ref.width-col)
                op=read_window(ref,row,col,h,w)
                label=read_window(cat,row,col,h,w,cat_offset)
                valid=(op==1)&np.isin(label,CLASSES)
                if not valid.any():
                    tile_done+=1
                    if tile_done % PROGRESS_EVERY_TILES == 0 or tile_done==total_tiles:
                        elapsed=time.monotonic()-started
                        eta=elapsed/tile_done*(total_tiles-tile_done)
                        print('Progress:', tile_done, total_tiles, 100 * tile_done / total_tiles, tile_with_targets, count_scanned, len(sums), elapsed / 60, eta / 60, flush=True)
                    continue
                tile_with_targets+=1
                # Read all neighbour inputs including a 25-pixel halo.
                rr=row-halo;cc=col-halo;H=h+2*halo;W=w+2*halo
                bb=read_window(files['building'],rr,cc,H,W,off['building'])
                ca=read_window(files['canopy'],rr,cc,H,W,off['canopy'])
                veg=read_window(files['vegetation'],rr,cc,H,W,off['vegetation'])
                f=local_features(bb,ca,veg,disk)
                loc=[x[halo:halo+h,halo:halo+w] for x in f]
                ii,jj=np.where(valid)
                if not len(ii):continue
                br=ii+row+off['building'][0];bc=jj+col+off['building'][1]
                tr=ii+row+off['canopy'][0];tc=jj+col+off['canopy'][1]
                if np.any(br<0)|np.any(br>=building.shape[0])|np.any(bc<0)|np.any(bc>=building.shape[1]):
                    raise ValueError('Open-space pixel outside building raster')
                if np.any(tr<0)|np.any(tr>=dist_canopy.shape[0])|np.any(tc<0)|np.any(tc>=dist_canopy.shape[1]):
                    raise ValueError('Open-space pixel outside canopy raster')
                adb=dist_build[br,bc]
                adt=dist_canopy[tr,tc]
                response_values = [
                    read_window(response_views[name],row,col,h,w)[ii,jj]
                    for name in RESPONSES
                ]
                feat=np.column_stack(
                    [f0[ii,jj] for f0 in loc]+[adb,adt]+response_values)
                pca=np.column_stack([read_window(pca_files[v],row,col,h,w,pca_offsets[v])[ii,jj] for v in PCA_FEATURES])
                joint=np.all(np.isfinite(feat),axis=1)&np.all(np.isfinite(pca[:,[PCA_FEATURES.index(v) for v in PCA_ACTIVE]]),axis=1)
                # Each feature has a sum and valid count; active features use exactly n_pixels.
                # EOS never restricts joint support or changes original sample weights.
                eos_sum,eos_area=eos_area_terms(files['eos'],ref,row,col,h,w)
                feat=np.column_stack([feat,np.where(np.isfinite(pca),pca,0),np.isfinite(pca).astype(float),
                                      eos_sum[ii,jj],eos_area[ii,jj]])
                globalrow=row+ii[joint];globalcol=col+jj[joint]
                labels=label[ii[joint],jj[joint]].astype('int32')
                for r,c,k,vals in zip(globalrow,globalcol,labels,feat[joint]):
                    key=(int(r)//(GRID_M//2),int(c)//(GRID_M//2),int(k))
                    buf=sums[key];buf[0]+=1;buf[1:]+=vals
                count_scanned+=int(joint.sum())
                tile_done+=1
                if tile_done % PROGRESS_EVERY_TILES == 0 or tile_done==total_tiles:
                    elapsed=time.monotonic()-started
                    eta=elapsed/tile_done*(total_tiles-tile_done)
                    print('Progress:', tile_done, total_tiles, 100 * tile_done / total_tiles, tile_with_targets, count_scanned, len(sums), elapsed / 60, eta / 60, flush=True)
            
        result=[]
        for (gr,gc,code),a in sorted(sums.items()):
            n=int(a[0])
            if n<MIN_JOINT_VALID_PIXELS:continue
            mean=a[1:]/n
            record=dict(grid_id=f'r{gr:04d}_c{gc:04d}',grid_row=gr,grid_col=gc,
                        class_label=code,n_pixels=n,area_m2=n*4.0)
            record.update(dict(zip(FEATURES+RESPONSES,mean)))
            start=1+len(FEATURES)+len(RESPONSES)
            for j,v in enumerate(PCA_FEATURES):
                count=a[start+len(PCA_FEATURES)+j]
                record[v]=a[start+j]/count if count else np.nan
                record[v+'_valid_pixels']=int(count)
            record['eos_mean_doy']=a[-2]/a[-1] if a[-1]>0 else np.nan
            record['eos_valid_area_m2']=a[-1]
            record['eos_valid_fraction']=a[-1]/(n*4.0)
            record.update(block_x=gc,block_y=gr,class_code=code,
                          sample_id=f'{gc}_{gr}_{code}',fraction_of_full_block=n*4/(GRID_M**2))
            result.append(record)
        df=pd.DataFrame.from_records(result)
        if df.empty:raise ValueError('No valid grid-class records; check coverage / alignment')
        outfile=OUT/'shared_samples.csv'
        df.to_csv(outfile,index=False,encoding='utf-8-sig')
        df.groupby('class_label').agg(n_samples=('grid_id','size'),n_pixels=('n_pixels','sum'),
                                      area_m2=('area_m2','sum')).reset_index().to_csv(
                                          OUT/'sample_class_summary.csv',index=False)
        (OUT/'method_configuration.json').write_text(json.dumps(dict(
            inputs=PATH,output=str(outfile),radius_m=RADIUS_M,grid_m=GRID_M,
            classes=CLASSES,feature_names=FEATURES,response_names=RESPONSES,
            response_alignment=response_metadata,
            optional_features=['eos_mean_doy'],
            eos_definition='1-based day since 2020-01-01; exact overlap-area mean on original joint support; all missing -> NaN; area_m2 unchanged', 
            n_joint_pixels=count_scanned,n_group_samples=len(df),tile_pixels=TILE,
            pca_active=PCA_ACTIVE,pca_features=PCA_FEATURES,parallel_horizon=False,
            missing_rule='jointly finite PCA_ACTIVE, all FEATURES and S/G/C/D on open pixels of each grid-class; valid zeros and negative EVI retained',
            aggregation='mean over the same jointly valid aligned 2-m pixels; minimum count controlled by MIN_JOINT_VALID_PIXELS',
            min_joint_valid_pixels=MIN_JOINT_VALID_PIXELS),
            ensure_ascii=False,indent=2),encoding='utf-8')
        print('Saved:', outfile, len(df), flush=True)
    finally:
        for view in response_views.values():
            if isinstance(view, WarpedVRT):
                view.close()
        for src in files.values():src.close()
        for src in pca_files.values():src.close()

if __name__=='__main__':
    main()
