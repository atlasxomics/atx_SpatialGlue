import copy
import glob
import json
import gc
import logging
import os
import pandas as pd
import pickle
import random
import shutil
import subprocess
import sys
from typing import Optional

import numpy as np

from scipy import sparse

from atx_common import Genome
from latch.functions.messages import message
from latch.resources.tasks import custom_task
from latch.types import LatchDir, LatchFile
from latch.types.plots import (
    PlotsArtifact,
    PlotsArtifactBindings,
    PlotsArtifactTemplate,
    Widget,
)

import wf.correlation as corr
from wf.coverage import export_archr_cluster_coverages, export_cluster_coverages
import wf.genestats as gs
from wf.markers import write_cluster_marker_outputs
from wf.peak2gene import run_archr_peak2gene, write_peak2gene_skip
import wf.plotting as pl
import wf.utils as utils

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)


def write_plots_artifact(out_dir: str, data_path: str, genome: str) -> None:
    logging.info("Making Plots Artifact...")
    artifact = PlotsArtifact(
        bindings=PlotsArtifactBindings(
            plot_templates=[
                PlotsArtifactTemplate(
                    template_id="1618",
                    widgets=[
                        Widget(
                            transform_id="494266",
                            key="data_path",
                            value=data_path,
                        ),
                        Widget(
                            transform_id="494261",
                            key="coverages_genome",
                            value=genome,
                        ),
                    ],
                )
            ]
        )
    )

    artifacts_dir = os.path.join(out_dir, "Launch_Plots")
    os.makedirs(artifacts_dir, exist_ok=True)
    with open(os.path.join(artifacts_dir, "artifact.json"), "w") as f:
        json.dump(artifact.asdict(), f, indent=2)


def _top_svg_payload(svg_df: Optional[pd.DataFrame], top_n: int = 10) -> dict:
    if svg_df is None or svg_df.empty:
        return {
            "genes": np.asarray([], dtype=object),
            "scores": np.asarray([], dtype=np.float32),
            "score_name": "I",
        }

    score_name = "I" if "I" in svg_df.columns else str(svg_df.columns[0])
    top = svg_df.head(top_n)
    return {
        "genes": np.asarray(top.index.astype(str), dtype=object),
        "scores": top[score_name].astype(float).to_numpy(dtype=np.float32),
        "score_name": score_name,
    }


def _top_gene_signal_payload(
    X,
    gene_names,
    signal_name: str,
    signal_source: str,
    top_n: int = 10,
) -> dict:
    totals = np.asarray(X.sum(axis=0)).ravel().astype(float)
    genes = np.asarray(pd.Index(gene_names).astype(str), dtype=object)
    if totals.size == 0 or genes.size == 0:
        order = np.asarray([], dtype=int)
    else:
        sortable = np.nan_to_num(totals, nan=-np.inf)
        order = np.argsort(sortable)[::-1][:top_n]

    return {
        "genes": genes[order],
        "values": totals[order].astype(np.float32),
        "signal_name": signal_name,
        "signal_source": signal_source,
    }


def _write_plotting_gene_lists(
    adata,
    svg_payload: dict,
    signal_payload: dict,
) -> None:
    adata.uns["plotting_top_genes"] = {
        "top_10_svgs": svg_payload["genes"],
        "top_10_svg_scores": svg_payload["scores"],
        "top_10_svg_score_name": svg_payload["score_name"],
        "top_10_highest_gene_signal": signal_payload["genes"],
        "top_10_highest_gene_signal_values": signal_payload["values"],
        "gene_signal_name": signal_payload["signal_name"],
        "gene_signal_source": signal_payload["signal_source"],
    }


@custom_task(cpu=4, memory=576, storage_gib=1000)
def glue_preprocess_task(
    project_name: str,
    wt_anndata: LatchFile,
    ge_anndata: LatchFile,
    atac_anndata: Optional[LatchFile] = None,
) -> LatchDir:
    import anndata as ad
    import torch

    # ------------------ Initialize ---------------------
    logging.info("Starting glue preprocessing task...")
    out_dir = f"/root/{project_name}_preprocess"
    os.makedirs(out_dir, exist_ok=True)

    random.seed(utils.SEED)
    np.random.seed(utils.SEED)
    torch.manual_seed(utils.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(utils.SEED)

    logging.info("Reading WT AnnData...")
    rna = ad.read_h5ad(wt_anndata.local_path)

    atac = None
    if atac_anndata is not None:
        logging.info("Reading ATAC tile AnnData...")
        atac = ad.read_h5ad(atac_anndata.local_path)
    else:
        logging.info(
            "No ATAC tile AnnData provided; coverage export will require an "
            "ArchRProject."
        )

    logging.info("Reading gene accessibility AnnData...")
    ge = ad.read_h5ad(ge_anndata.local_path)
    utils.log_matrix_stats(rna.X, "RNA X")
    utils.log_matrix_stats(ge.X, "Gene accessibility X")
    if atac is not None:
        utils.log_matrix_stats(atac.X, "ATAC tile X")
    utils.log_peak_memory("loading input AnnData objects")

    atac_n_obs = atac.n_obs if atac is not None else "not provided"
    logging.info(f"n_obs RNA: {rna.n_obs} n_obs ATAC tiles: {atac_n_obs} n_obs GE: {ge.n_obs}")
    logging.info(f"\nRNA obs_names examples: {list(map(str, rna.obs_names[:5]))}")
    if atac is not None:
        logging.info(f"ATAC obs_names examples: {list(map(str, atac.obs_names[:5]))}")
    logging.info(f"GE obs_names examples: {list(map(str, ge.obs_names[:5]))}")

    rna.obs_names = utils.ensure_obs_run_barcodes(rna, "RNA")
    if atac is not None:
        atac.obs_names = utils.ensure_obs_run_barcodes(atac, "ATAC")
    ge.obs_names = utils.ensure_obs_run_barcodes(ge, "Gene accessibility")

    rna.var_names = utils.ensure_var_gene_symbols(rna, "RNA", min_fraction=0.5)
    ge.var_names = utils.ensure_var_gene_symbols(ge, "GE", min_fraction=0.5)

    rna.var_names_make_unique()
    ge.var_names_make_unique()

    rna_matched, ge_matched, atac_tiles_matched = utils.align_modalities(
        rna, ge, atac, inplace=True
    )
    # The matched names intentionally point at the same, now-subset objects.
    # Remove the extra local references before allocating LSI workspaces.
    del rna, ge, atac
    gc.collect()
    if atac_tiles_matched is None:
        logging.info(f"Matched barcodes across RNA/GE: {rna_matched.n_obs} spots")
    else:
        logging.info(
            "Matched barcodes across RNA/GE/ATAC tiles: "
            f"{rna_matched.n_obs} spots"
        )
    utils.log_peak_memory("aligning modalities")

    # -------------------- GE cleanup + LSI --------------------
    logging.info("Cleaning gene accessibility AnnData...")
    ge_sums = np.asarray(ge_matched.X.sum(axis=0)).ravel()

    keep_var = ge_sums > 0
    if (~keep_var).sum():
        logging.info(
            "Ignoring %d zero-signal GE features during LSI; retaining them "
            "in the AnnData avoids another full-object copy.",
            int((~keep_var).sum()),
        )
    del ge_sums, keep_var

    logging.info("LSI on gene accessibility AnnData...")
    ge_lsi = utils.compute_lsi(ge_matched.X)
    ge_matched.obsm["X_lsi"] = ge_lsi
    ge_matched.obsm["feat"] = ge_lsi
    logging.info(f"GE SpatialGlue features: {ge_matched.obsm['feat'].shape}")
    utils.log_peak_memory("gene accessibility LSI")

    # -------------------- RNA features with HVG guard ------------------
    logging.info("Adding feat to WT AnnData...")
    utils.add_rna_features(rna_matched)
    utils.log_peak_memory("RNA feature extraction")

    logging.info("Writing prepared SpatialGlue inputs...")
    rna_matched.write(f"{out_dir}/rna_prepared.h5ad")
    ge_matched.write(f"{out_dir}/ge_prepared.h5ad")
    if atac_tiles_matched is not None:
        atac_tiles_matched.write(f"{out_dir}/atac_tiles_prepared.h5ad")
    pd.DataFrame([{
        "has_atac_tiles": bool(atac_tiles_matched is not None),
    }]).to_csv(f"{out_dir}/prepared_manifest.csv", index=False)

    return LatchDir(out_dir, f"latch:///copro_integration_analysis/{project_name}/preprocess")


@custom_task(cpu=64, memory=576, storage_gib=1000)
def glue_train_task(
    project_name: str,
    prepared_dir: LatchDir,
    n_neighbors: int = 15,
    min_cluster_size: int = 200,
    resolutions: str = utils.DEFAULT_RESOLUTIONS,
    chosen_resolution: float = 0.0,
    spatialglue_model_pickle: Optional[LatchFile] = None,
) -> LatchDir:
    import anndata as ad
    import scanpy as sc
    import torch
    import SpatialGlue.SpatialGlue_pyG as spatialglue_pyg
    from SpatialGlue.preprocess import construct_neighbor_graph

    # ------------------ Initialize ---------------------
    logging.info("Starting glue training task...")
    out_dir = f"/root/{project_name}_coverages"
    os.makedirs(out_dir, exist_ok=True)
    figures_dir = utils.figures_dir(out_dir)

    random.seed(utils.SEED)
    np.random.seed(utils.SEED)
    torch.manual_seed(utils.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(utils.SEED)

    logging.info("Reading prepared SpatialGlue inputs...")
    rna_prepared_path = LatchFile(
        f"{prepared_dir.remote_path}/rna_prepared.h5ad"
    ).local_path
    ge_prepared_path = LatchFile(
        f"{prepared_dir.remote_path}/ge_prepared.h5ad"
    ).local_path
    prepared_manifest_path = LatchFile(
        f"{prepared_dir.remote_path}/prepared_manifest.csv"
    ).local_path
    prepared_manifest = pd.read_csv(prepared_manifest_path)
    has_atac_tiles = utils.as_bool(prepared_manifest.loc[0, "has_atac_tiles"])
    if has_atac_tiles:
        atac_tiles_prepared_path = LatchFile(
            f"{prepared_dir.remote_path}/atac_tiles_prepared.h5ad"
        ).local_path
    else:
        atac_tiles_prepared_path = None

    rna_matched = sc.read_h5ad(rna_prepared_path)
    ge_matched = sc.read_h5ad(ge_prepared_path)
    # ATAC tiles are not consumed by SpatialGlue training. Load them only when
    # cluster annotations are ready to be copied into the final output.
    atac_shape = "deferred" if atac_tiles_prepared_path is not None else "not provided"
    logging.info(
        f"Prepared inputs loaded: RNA {rna_matched.shape}, GE {ge_matched.shape}, "
        f"ATAC tiles {atac_shape}"
    )
    utils.log_peak_memory("loading SpatialGlue training inputs")

    # -------------------- Train or load SpatialGlue --------------------
    if spatialglue_model_pickle is not None:
        logging.info(
            "Loading existing SpatialGlue_model.pickle; skipping SpatialGlue "
            "neighbor-graph construction and training."
        )
        with open(spatialglue_model_pickle.local_path, "rb") as f:
            out = pickle.load(f)
        if not isinstance(out, dict) or "SpatialGlue" not in out:
            raise ValueError(
                "spatialglue_model_pickle must contain a dict with a "
                "'SpatialGlue' embedding, as written by this workflow."
            )
        rna_result = rna_matched
        ge_result = ge_matched
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        logging.info("construct_neighbor_graph...")
        data = construct_neighbor_graph(
            rna_matched, ge_matched, datatype="Spatial-epigenome-transcriptome"
        )
        utils.log_peak_memory("constructing SpatialGlue neighbor graphs")

        logging.info("Train_SpatialGlue...")
        # SpatialGlue 1.1.5 densifies all four n_obs-by-n_obs adjacency matrices
        # in its constructor. Replace that module-level hook with an equivalent
        # sparse implementation before instantiating the trainer.
        spatialglue_pyg.adjacent_matrix_preprocessing = (
            utils.spatialglue_sparse_adjacency_preprocessing
        )
        model = spatialglue_pyg.Train_SpatialGlue(
            data,
            datatype="Spatial-epigenome-transcriptome",
            random_seed=utils.SEED,
            device=device,
        )
        utils.log_peak_memory("initializing the SpatialGlue model")
        logging.info("training...")
        out = model.train()

        rna_result = data["adata_omics1"]
        ge_result = data["adata_omics2"]
        # The graph tensors and the trainer's last autograd graph are not needed
        # downstream. Release them before UMAP, marker, and plotting allocations.
        del model, data
        for obj in (rna_result, ge_result):
            obj.uns.pop("adj_spatial", None)
            if "adj_feature" in obj.obsm:
                del obj.obsm["adj_feature"]
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        utils.log_peak_memory("releasing SpatialGlue training graphs")

    out["SpatialGlue"] = utils.to_numpy_array(out["SpatialGlue"])
    for key in ["alpha", "alpha_omics1", "alpha_omics2"]:
        if key in out and out.get(key) is not None:
            out[key] = utils.to_numpy_array(out[key])
    if out["SpatialGlue"].shape[0] != rna_result.n_obs:
        raise ValueError(
            "Loaded SpatialGlue embedding has "
            f"{out['SpatialGlue'].shape[0]} rows, but prepared RNA has "
            f"{rna_result.n_obs} observations. Use a pickle generated from "
            "the same prepared inputs."
        )

    # Collect embeddings/weights on an AnnData for downstream analysis
    logging.info("Building lightweight clustering AnnData...")
    # Clustering needs observation metadata, spatial coordinates, and the joint
    # embedding—not a duplicate of every RNA matrix and layer.
    adata = ad.AnnData(obs=rna_result.obs.copy())
    if "spatial" in rna_result.obsm:
        adata.obsm["spatial"] = np.asarray(rna_result.obsm["spatial"]).copy()
    adata.obsm["SpatialGlue"] = out["SpatialGlue"]
    adata.obsm["alpha"] = out.get("alpha")
    adata.obsm["alpha_omics1"] = out.get("alpha_omics1")
    adata.obsm["alpha_omics2"] = out.get("alpha_omics2")

    # -------------------- Neighbors/UMAP/Leiden --------------------
    logging.info("clustering on spatialglue dims...")
    sc.pp.neighbors(
        adata, use_rep="SpatialGlue", n_neighbors=n_neighbors, random_state=utils.SEED
    )
    sc.tl.umap(adata, random_state=utils.SEED)

    sweep_rows = []
    final_raw_key = None
    final_merged_key = None
    best_moran = None
    best_raw_key = None
    best_merged_key = None
    best_resolution = None
    connectivities = utils.spatial_connectivities(adata, n_neighbors=n_neighbors)
    resolutions_to_run = (
        [float(chosen_resolution)]
        if chosen_resolution != 0
        else utils.parse_resolutions(resolutions)
    )
    if chosen_resolution != 0:
        logging.info(
            "Using clustering override resolution %s; skipping resolution sweep.",
            f"{chosen_resolution:g}",
        )

    for resolution in resolutions_to_run:
        key = f"sg_leiden_{utils.resolution_suffix(resolution)}"
        merged_key = f"{key}_merged"
        sc.tl.leiden(
            adata, resolution=resolution, random_state=utils.SEED, key_added=key
        )
        adata.obs[key] = adata.obs[key].astype("category")

        utils.merge_small_clusters(
            adata,
            cluster_key=key,
            embed_key="SpatialGlue",
            min_cells=min_cluster_size,
            new_key=merged_key,
            verbose=True,
        )

        cluster_morans_i = utils.morans_i(
            connectivities,
            adata.obs[merged_key].cat.codes.values,
        )
        sweep_rows.append({
            "resolution": resolution,
            "raw_key": key,
            "merged_key": merged_key,
            "n_clusters_raw": int(adata.obs[key].nunique()),
            "n_clusters_merged": int(adata.obs[merged_key].nunique()),
            "morans_i": cluster_morans_i,
            "min_cluster_size": int(min_cluster_size),
            "n_neighbors": int(n_neighbors),
        })
        logging.info(
            f"Resolution {resolution:g}: {adata.obs[key].nunique()} raw "
            f"clusters, {adata.obs[merged_key].nunique()} merged clusters, "
            f"Moran's I={cluster_morans_i:.4f}"
        )

        if best_moran is None or cluster_morans_i > best_moran:
            best_moran = cluster_morans_i
            best_raw_key = key
            best_merged_key = merged_key
            best_resolution = resolution

        if chosen_resolution != 0 and np.isclose(resolution, chosen_resolution):
            final_raw_key = key
            final_merged_key = merged_key

    if chosen_resolution == 0:
        final_raw_key = best_raw_key
        final_merged_key = best_merged_key
        chosen_resolution = best_resolution
        logging.info(
            f"Auto-selected resolution {chosen_resolution:g} with "
            f"Moran's I={best_moran:.4f}"
        )

    if final_raw_key is None or final_merged_key is None:
        requested_resolution = chosen_resolution
        final_raw_key = best_raw_key
        final_merged_key = best_merged_key
        chosen_resolution = best_resolution
        warning = (
            f"chosen_resolution={requested_resolution:g} was not found in "
            f"resolutions={resolutions}. Falling back to resolution "
            f"{chosen_resolution:g}, which had the best Moran's I="
            f"{best_moran:.4f}."
        )
        logging.warning(warning)
        message(typ="warning", data={"title": "Resolution override not found", "body": warning})

    adata.obs["sg_clusters"] = adata.obs[final_merged_key].astype("category")

    sweep_path = utils.table_path(out_dir, "spatialglue_cluster_sweep.csv")
    pd.DataFrame(sweep_rows).to_csv(sweep_path, index=False)
    logging.info(f"Saved SpatialGlue cluster sweep: {sweep_path}")

    # -------------------- Plots --------------------
    logging.info("Plotting figures...")
    sc.settings.figdir = figures_dir
    cluster_result_keys = []
    for row in sweep_rows:
        cluster_result_keys.extend([row["raw_key"], row["merged_key"]])
    cluster_result_keys.append("sg_clusters")
    cluster_plot_keys = [row["merged_key"] for row in sweep_rows]
    cluster_plot_keys.append("sg_clusters")
    pl.write_cluster_resolution_plots(out_dir, adata, cluster_plot_keys)
    spatial_clusters = utils.fig_path(out_dir, "clustering/spatial_sg_clusters.png")
    if os.path.exists(spatial_clusters):
        shutil.copyfile(
            spatial_clusters,
            utils.fig_path(out_dir, "spatial_sg_clusters.png"),
        )
    sc.pl.umap(
        adata,
        color=["sg_clusters"],
        size=utils.SCANPY_CLUSTER_POINT_SIZE,
        save=".png",
    )

    # -------------------- Save data --------------------
    # Copy new clustering results
    result_objects = [rna_result, ge_result]
    for obj in result_objects:
        for old_key in ["sg_leiden", "sg_leiden_merged", "sg_merged_leiden"]:
            if old_key in obj.obs.columns:
                del obj.obs[old_key]
        for key in cluster_result_keys:
            if key in adata.obs.columns:
                obj.obs[key] = adata.obs.loc[obj.obs_names, key].astype(str).values
                obj.obs[key] = obj.obs[key].astype("category")

    for obj in [rna_result, ge_result]:
        obj.obsm["SpatialGlue"] = adata.obsm["SpatialGlue"]
        if "X_umap" in adata.obsm:
            obj.obsm["CoPro_umap"] = adata.obsm["X_umap"]
        obj.uns["spatialglue_umap_params"] = {
            "source_representation": "SpatialGlue",
            "n_neighbors": int(n_neighbors),
            "random_state": int(utils.SEED),
        }
    for key in ["alpha", "alpha_omics1", "alpha_omics2"]:
        if key in adata.obsm and adata.obsm[key] is not None:
            rna_result.obsm[key] = adata.obsm[key]

    marker_jobs = [
        (rna_result, "RNA", "rna_"),
        (ge_result, "GE", "ge_"),
    ]
    for marker_adata, modality_name, output_prefix in marker_jobs:
        try:
            write_cluster_marker_outputs(
                marker_adata,
                out_dir,
                cluster_key="sg_clusters",
                marker_top_n=50,
                modality_name=modality_name,
                output_prefix=output_prefix,
            )
        except Exception as e:
            warning = (
                f"Skipping {modality_name} cluster marker genes after error: {e}"
            )
            logging.exception(warning)
            message(typ="warning", data={"title": warning, "body": warning})

    # -------------------- Spatial autocorrelation --------------------
    svg_payloads = {
        "rna": _top_svg_payload(None),
        "ge": _top_svg_payload(None),
    }
    if "spatial" in rna_result.obsm:
        for mod_adata, modality, prefix in [
            (rna_result, "RNA", "rna"),
            (ge_result, "GE", "ge"),
        ]:
            try:
                svg_df = utils.run_spatial_autocorr(
                    mod_adata, n_jobs=4
                )
                svg_payloads[prefix] = _top_svg_payload(svg_df)
                svg_df.to_csv(
                    utils.table_path(out_dir, f"svg_{prefix}.csv")
                )
                pl.plot_svg_spatial(
                    mod_adata,
                    svg_df,
                    out_dir=out_dir,
                    filename=f"svg_spatial_{prefix}.png",
                    modality=modality,
                    top_n=10,
                )
            except Exception as e:
                warning = f"Spatial autocorrelation failed for {modality}: {e}"
                logging.exception(warning)
                message(
                    typ="warning",
                    data={"title": f"SVG {modality} failed", "body": warning},
                )

    logging.info("Writing data...")
    for obj in result_objects:
        utils.strip_plotting_embeddings(obj)

    if atac_tiles_prepared_path is not None:
        logging.info("Reading deferred ATAC tile AnnData...")
        atac_tiles_matched = sc.read_h5ad(atac_tiles_prepared_path)
        for old_key in ["sg_leiden", "sg_leiden_merged", "sg_merged_leiden"]:
            if old_key in atac_tiles_matched.obs.columns:
                del atac_tiles_matched.obs[old_key]
        for key in cluster_result_keys:
            if key in adata.obs.columns:
                values = adata.obs.loc[atac_tiles_matched.obs_names, key]
                atac_tiles_matched.obs[key] = values.astype(str).values
                atac_tiles_matched.obs[key] = atac_tiles_matched.obs[key].astype(
                    "category"
                )
        utils.strip_plotting_embeddings(atac_tiles_matched)
        atac_tiles_matched.write(f"{out_dir}/atac_tiles_copro.h5ad")
        del atac_tiles_matched
        gc.collect()

    try:
        X_rna_counts, rna_counts_source = gs.get_rna_counts_matrix(rna_result)
        rna_top_gene_signal = _top_gene_signal_payload(
            X_rna_counts,
            rna_result.var_names,
            signal_name="RNA UMI count",
            signal_source=rna_counts_source,
        )
    except Exception as e:
        logging.exception("Unable to compute top RNA gene count list: %s", e)
        rna_top_gene_signal = _top_gene_signal_payload(
            np.zeros((rna_result.n_obs, 0), dtype=np.float32),
            [],
            signal_name="RNA UMI count",
            signal_source="unavailable",
        )

    ge_top_gene_signal = _top_gene_signal_payload(
        ge_result.X,
        ge_result.var_names,
        signal_name="gene accessibility score",
        signal_source="X",
    )

    plotting_categorical_obs_keep = {
        "sample",
        "condition",
        "cluster",
        "sg_cluster",
        "sg_clusters",
    }
    plotting_obs_drop = {
        "on_off",
        "row",
        "col",
        "row_x",
        "col_x",
        "row_y",
        "col_y",
        "xcor",
        "ycor",
        "sample_name",
    }
    ge_plotting = utils.make_plotting_anndata(
        ge_result,
        matrix_dtype=np.float16,
        force_dense=True,
        categorical_obs_keep=plotting_categorical_obs_keep,
        obs_drop=plotting_obs_drop,
        obs_rename={
            "sg_clusters": "CoPro_cluster",
            "cluster": "ATAC_cluster",
        },
    )
    rna_plotting = utils.make_plotting_anndata(
        rna_result,
        matrix_dtype=np.float16,
        force_dense=True,
        categorical_obs_keep=plotting_categorical_obs_keep,
        obs_drop=plotting_obs_drop,
        obs_rename={
            "sg_clusters": "CoPro_cluster",
            "cluster": "RNA_cluster",
        },
        x_priority=[
            "log1p",
            "lognorm",
            "counts_lognorm",
            "raw_lognorm",
            "normalized",
            "X",
        ],
    )
    if "ATAC_cluster" in ge_plotting.obs.columns:
        rna_plotting.obs["ATAC_cluster"] = ge_plotting.obs.loc[
            rna_plotting.obs_names, "ATAC_cluster"
        ].values
        rna_plotting.obs["ATAC_cluster"] = rna_plotting.obs[
            "ATAC_cluster"
        ].astype("category")
    if "RNA_cluster" in rna_plotting.obs.columns:
        ge_plotting.obs["RNA_cluster"] = rna_plotting.obs.loc[
            ge_plotting.obs_names, "RNA_cluster"
        ].values
        ge_plotting.obs["RNA_cluster"] = ge_plotting.obs[
            "RNA_cluster"
        ].astype("category")
    _write_plotting_gene_lists(
        rna_plotting,
        svg_payload=svg_payloads["rna"],
        signal_payload=rna_top_gene_signal,
    )
    _write_plotting_gene_lists(
        ge_plotting,
        svg_payload=svg_payloads["ge"],
        signal_payload=ge_top_gene_signal,
    )
    utils.order_plotting_obs_columns(ge_plotting)
    utils.order_plotting_obs_columns(rna_plotting)

    # Neighborhood plots use the same spatial spots for both modalities. Compute
    # each clustering's enrichment once on metadata and coordinates only, then
    # copy the small result matrices and matching cluster annotations to every
    # RNA/GE output. The large Squidpy neighbor graph is deliberately discarded.
    neighborhood_cluster_keys = [
        key
        for key in ("CoPro_cluster", "RNA_cluster", "ATAC_cluster")
        if key in ge_plotting.obs.columns and key in rna_plotting.obs.columns
    ]
    neighborhood_uns_keys = []
    if neighborhood_cluster_keys and "spatial_offset" in ge_plotting.obsm:
        neighborhood_uns_keys = utils.precompute_neighborhood_enrichment(
            ge_plotting,
            cluster_keys=neighborhood_cluster_keys,
            group_keys=("sample", "condition"),
            sample_key="sample",
            spatial_key="spatial_offset",
        )
    else:
        logging.warning(
            "Skipping neighborhood enrichment because cluster annotations or "
            "spatial_offset coordinates are unavailable."
        )
    for key in neighborhood_uns_keys:
        rna_plotting.uns[key] = copy.deepcopy(ge_plotting.uns[key])

    for result_obj in (rna_result, ge_result):
        for key in neighborhood_cluster_keys:
            result_obj.obs[key] = ge_plotting.obs.loc[
                result_obj.obs_names, key
            ].astype(str).values
            result_obj.obs[key] = result_obj.obs[key].astype("category")
        for key in neighborhood_uns_keys:
            result_obj.uns[key] = copy.deepcopy(ge_plotting.uns[key])

    utils.write_gene_chunked_h5ad(ge_plotting, f"{out_dir}/atac_gs_copro_sm.h5ad")
    utils.write_gene_chunked_h5ad(rna_plotting, f"{out_dir}/rna_copro_sm.h5ad")
    ge_result.write(f"{out_dir}/atac_gs_copro.h5ad")
    rna_result.write(f"{out_dir}/rna_copro.h5ad")
    pd.DataFrame([{
        "has_atac_tiles": bool(atac_tiles_prepared_path is not None),
        "rna_full_h5ad": "rna_copro.h5ad",
        "rna_plotting_h5ad": "rna_copro_sm.h5ad",
        "ge_full_h5ad": "atac_gs_copro.h5ad",
        "ge_plotting_h5ad": "atac_gs_copro_sm.h5ad",
        "atac_tiles_full_h5ad": "atac_tiles_copro.h5ad",
    }]).to_csv(f"{out_dir}/coverage_manifest.csv", index=False)

    with open(f"{out_dir}/SpatialGlue_model.pickle", "wb") as f:
        pickle.dump(out, f)

    legacy_figures = glob.glob("/root/figures/*")
    if legacy_figures:
        subprocess.run(["mv"] + legacy_figures + [figures_dir], check=False)

    return LatchDir(out_dir, f"latch:///copro_integration_analysis/{project_name}")


@custom_task(cpu=32, memory=126, storage_gib=1000)
def coverage_task(
    project_name: str,
    results_dir: LatchDir,
    archr_project: Optional[LatchDir] = None,
    generate_coverages: bool = True,
) -> LatchDir:
    import anndata as ad

    out_dir = f"/root/{project_name}_coverages"
    os.makedirs(out_dir, exist_ok=True)
    if not generate_coverages:
        msg = "Coverage track generation was disabled for this run."
        logging.info(msg)
        with open(f"{out_dir}/coverage_disabled.txt", "w") as f:
            f.write(f"{msg}\n")
        return LatchDir(out_dir, f"{results_dir.remote_path}/coverages")

    coverage_threads = "32"
    os.environ.setdefault("COVERAGE_THREADS", coverage_threads)
    os.environ.setdefault("ARCHR_THREADS", coverage_threads)
    os.environ.setdefault("OMP_NUM_THREADS", coverage_threads)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", coverage_threads)
    os.environ.setdefault("MKL_NUM_THREADS", coverage_threads)
    os.environ.setdefault("NUMEXPR_NUM_THREADS", coverage_threads)

    manifest_path = LatchFile(f"{results_dir.remote_path}/coverage_manifest.csv").local_path
    manifest = pd.read_csv(manifest_path)
    has_atac_tiles = utils.as_bool(manifest.loc[0, "has_atac_tiles"])
    if not has_atac_tiles and archr_project is None:
        msg = (
            "No ATAC tile matrix or ArchRProject was provided, so coverage "
            "track generation was skipped."
        )
        logging.warning(msg)
        message(typ="warning", data={"title": "Coverage skipped", "body": msg})
        with open(f"{out_dir}/coverage_skipped.txt", "w") as f:
            f.write(f"{msg}\n")
        return LatchDir(out_dir, f"{results_dir.remote_path}/coverages")

    rna_path = LatchFile(f"{results_dir.remote_path}/rna_copro.h5ad").local_path
    logging.info("Reading clustered RNA AnnData for coverage export...")
    rna = ad.read_h5ad(rna_path)

    if has_atac_tiles:
        if archr_project is not None:
            msg = (
                "Both ATAC tile AnnData and ArchRProject were provided. Using "
                "the ATAC tile AnnData coverage path."
            )
            logging.warning(msg)
            message(typ="warning", data={"title": "Coverage source", "body": msg})

        logging.info("Downloading clustered ATAC AnnData for coverage export...")
        atac_path = LatchFile(f"{results_dir.remote_path}/atac_tiles_copro.h5ad").local_path
        logging.info("Reading clustered ATAC AnnData object...")
        atac = ad.read_h5ad(atac_path)
        export_cluster_coverages(out_dir, atac, rna)
    else:
        logging.info("Using ArchRProject for coverage export...")
        export_archr_cluster_coverages(out_dir, archr_project.local_path, rna)

    return LatchDir(out_dir, f"{results_dir.remote_path}/coverages")


@custom_task(cpu=1, memory=4, storage_gib=10)
def finalize_task(
    results_dir: LatchDir,
    coverage_dir: LatchDir,
    peak2gene_dir: LatchDir,
    preprocess_dir: LatchDir,
) -> LatchDir:
    logging.info(f"Coverage outputs written to: {coverage_dir.remote_path}")
    logging.info(f"Peak2Gene outputs written to: {peak2gene_dir.remote_path}")
    logging.info(f"Deleting preprocess checkpoint: {preprocess_dir.remote_path}")
    try:
        subprocess.run(
            ["latch", "rmr", "-y", "--no-glob", preprocess_dir.remote_path],
            check=True,
        )
    except Exception as e:
        warning = (
            "Unable to delete preprocess checkpoint after workflow completion: "
            f"{e}"
        )
        logging.exception(warning)
        message(typ="warning", data={"title": "Preprocess cleanup failed", "body": warning})
    return results_dir


@custom_task(cpu=8, memory=64, storage_gib=1000)
def peak2gene_task(
    project_name: str,
    results_dir: LatchDir,
    peak2gene_archr_project: Optional[LatchDir] = None,
    genes_of_interest: Optional[str] = None,
) -> LatchDir:
    import anndata as ad

    out_dir = f"/root/{project_name}_peak2gene"
    os.makedirs(out_dir, exist_ok=True)
    remote_path = f"{results_dir.remote_path}/peak2gene"

    if peak2gene_archr_project is None:
        msg = (
            "No Peak2Gene ArchRProject was provided, so Peak2Gene link "
            "generation was skipped."
        )
        logging.info(msg)
        write_peak2gene_skip(out_dir, msg)
        return LatchDir(out_dir, remote_path)

    try:
        rna_path = LatchFile(f"{results_dir.remote_path}/rna_copro.h5ad").local_path
        logging.info("Reading clustered RNA AnnData for Peak2Gene export...")
        rna = ad.read_h5ad(rna_path)
        run_archr_peak2gene(
            out_dir=out_dir,
            archr_project_path=peak2gene_archr_project.local_path,
            rna=rna,
            genes_of_interest=genes_of_interest,
        )
    except Exception as e:
        msg = (
            "Peak2Gene link generation failed and was skipped. "
            f"Reason: {e}"
        )
        logging.exception(msg)
        message(typ="warning", data={"title": "Peak2Gene skipped", "body": msg})
        write_peak2gene_skip(out_dir, msg)

    return LatchDir(out_dir, remote_path)


@custom_task(cpu=8, memory=256, storage_gib=1000)
def corr_task(
    project_name: str,
    results_dir: LatchDir,
    ge_anndata: LatchFile,
    coverages_genome: Genome,
    min_frac_expressing: float = 0.05,
    genes_of_interest: Optional[str] = None,
) -> LatchDir:
    import anndata as ad

    out_dir = f"/root/{project_name}"
    os.makedirs(out_dir, exist_ok=True)
    coverages_genome = coverages_genome.value

    # Download and read data -----------------------------------------------
    logging.info("Downloading RNA data...")
    # Add check if exists on latch
    rna_path = LatchFile(f"{results_dir.remote_path}/rna_copro.h5ad").local_path

    logging.info("Downloading Gene Accessibility data...")
    ge_path = ge_anndata.local_path

    logging.info("Reading RNA data...")
    rna = ad.read_h5ad(rna_path)
    logging.info("Reading Gene Accessibility data...")
    ge = ad.read_h5ad(ge_path)

    logging.info("Preparing data for correlation...")
    rna.obs_names = utils.ensure_obs_run_barcodes(rna, "RNA")
    ge.obs_names = utils.ensure_obs_run_barcodes(ge, "Gene accessibility")

    # Make sure at least half are gene symbols
    rna.var_names = utils.ensure_var_gene_symbols(rna, "RNA", min_fraction=0.5)
    ge.var_names = utils.ensure_var_gene_symbols(ge, "GE", min_fraction=0.5)

    # Get Spearman correlation table -----------------------------------------
    rna.var_names_make_unique()
    ge.var_names_make_unique()

    # Keep row/column index maps instead of copying synchronized AnnData objects
    # and all of their layers. Lightweight metadata objects support reports;
    # IndexedMatrix materializes only each requested gene chunk.
    alignment = corr.alignment_indexers(rna, ge)
    rna_sub = corr.aligned_metadata(rna, alignment.rna_obs, alignment.rna_var)
    ge_sub = corr.aligned_metadata(ge, alignment.ge_obs, alignment.ge_var)
    genes = alignment.genes
    logging.info(
        "Aligned correlation inputs: %d observations, %d genes",
        len(alignment.obs_names),
        len(genes),
    )

    logging.info("Selecting matrices for correlation...")
    # Prefer monotonic transform (normalized/log1p/counts layers)
    preferred_layers = ["log1p", "lognorm", "normalized", "counts"]
    X_rna = None
    for layer in preferred_layers:
        if layer in rna.layers:
            logging.info(f"Using RNA layer '{layer}' for correlation")
            message(
                typ="info",
                data={
                    "title": "RNA Layers", "body":
                    f"Using RNA layer '{layer}' for correlation"
                }
            )
            X_rna = corr.IndexedMatrix(
                rna.layers[layer], alignment.rna_obs, alignment.rna_var
            )
            break
    if X_rna is None:  # Fall back to .X with warning
        logging.warning(
            "RNA layers normalized/log1p/counts not found; using RNA .X"
        )
        message(
            typ="warning",
            data={
                "title": "RNA Layers",
                "body": """Using RNA .X for correlation analysis.  If
                Transcriptome AnnData is from an RNAQC or optimize_wt Workflow,
                this represents scaled data which is suboptimal for
                correlations."""
            }
        )
        X_rna = corr.IndexedMatrix(rna.X, alignment.rna_obs, alignment.rna_var)
    X_ge = corr.IndexedMatrix(ge.X, alignment.ge_obs, alignment.ge_var)

    # Gene stats ------------------------------------------------------------
    X_rna_counts, rna_source = corr.indexed_rna_counts(rna, alignment)
    del rna, ge, alignment
    gc.collect()
    utils.log_peak_memory("preparing indexed correlation inputs")

    # Drop unaligned GE cells/genes before allocating CSC. Keep this separate
    # from conversion so assigning X_ge releases the full source first.
    X_ge = corr.materialize_aligned_matrix(X_ge)
    gc.collect()
    utils.log_peak_memory("subsetting GE to aligned cells and genes")

    # The retained matrices are accessed gene-by-gene for statistics,
    # correlation, and reports. One CSC conversion avoids rescanning every CSR
    # row for each chunk while keeping storage linear in the number of nonzeros.
    column_cache = {}
    X_ge = corr.optimize_indexed_matrix_columns(X_ge, column_cache)
    gc.collect()
    utils.log_peak_memory("converting GE correlation source to CSC")
    X_rna = corr.optimize_indexed_matrix_columns(X_rna, column_cache)
    X_rna_counts = corr.optimize_indexed_matrix_columns(
        X_rna_counts, column_cache
    )
    del column_cache
    gc.collect()
    utils.log_peak_memory("converting RNA correlation sources to CSC")

    rna_stats = gs.compute_gene_stats_matrix(
        X_rna_counts, genes, prefix="rna_umi", include_minmax_nonzero=True
    )
    utils.log_peak_memory("computing RNA correlation gene statistics")
    mean_umi = rna_stats["rna_umi_mean"].to_numpy()
    frac_expressing = rna_stats["rna_umi_detect_rate"].to_numpy()
    keep = frac_expressing >= float(min_frac_expressing)
    n_keep = int(keep.sum())
    filter_stats = pd.DataFrame({
        "gene": genes.astype(str).values,
        "corr_mean_umi": mean_umi,
        "corr_frac_expressing": frac_expressing,
        "passes_corr_filter": keep,
        "corr_min_frac_expressing": float(min_frac_expressing),
    })

    ge_stats = gs.compute_gene_stats_matrix(
        X_ge,
        genes,
        prefix="ge_norm",
        include_minmax_nonzero=False
    )
    utils.log_peak_memory("computing GE correlation gene statistics")

    # Merge all stats before correlation so the workflow still produces a
    # useful QC table if all genes fail the correlation filters.
    stats = (
        rna_stats.merge(ge_stats, on="gene", how="inner")
        .merge(filter_stats, on="gene", how="inner")
    )

    res_path = utils.table_path(out_dir, "atac-ge_vs_rna_spearman.csv")
    if n_keep == 0:
        msg = (
            "No genes passed correlation filters: "
            f"fraction expressing >= {min_frac_expressing}. "
            "Skipping correlation table generation and correlation plots."
        )
        logging.warning(msg)
        message(
            typ="warning",
            data={
                "title": "No correlation genes",
                "body": msg,
            },
        )
        pd.DataFrame(columns=[
            "gene",
            "spearman_rho",
            "pval",
            "qval_bh",
            "mean_RNA",
            "mean_GA",
            "abs_rho",
        ]).to_csv(res_path, index=False)
        pd.DataFrame(columns=[
            "gene",
            "spearman_r",
            "mean_umi",
            "frac_expressing",
            "pval",
            "qval_bh",
        ]).to_csv(
            utils.table_path(out_dir, "atac_rna_spearman_all_genes.csv"),
            index=False,
        )
        logging.info(f"Saved empty Spearman results: {res_path}")

        stats_path = utils.table_path(out_dir, "gene_stats.csv")
        stats.to_csv(stats_path, index=False)
        logging.info(f"Saved: {stats_path} (RNA counts source: {rna_source})")
        report_genes = pl.selected_report_genes(genes_of_interest, genes)
        pl.write_spatial_expression_reports(
            out_dir=out_dir,
            rna=rna_sub,
            ge=ge_sub,
            genes=genes,
            X_rna=X_rna,
            X_ge=X_ge,
            report_genes=report_genes,
        )
        pl.write_spatial_cluster_reports(out_dir, rna_sub, ge_sub)
        pl.write_umi_reports(
            out_dir=out_dir,
            rna=rna_sub,
            genes=genes,
            X_counts=X_rna_counts,
            X_expr=X_rna,
            report_genes=report_genes,
        )
        write_plots_artifact(
            out_dir=out_dir,
            data_path=results_dir.remote_path,
            genome=coverages_genome,
        )
        return LatchDir(out_dir, f"latch:///copro_integration_analysis/{project_name}")

    logging.info(
        f"Correlation filters retained {n_keep}/{len(genes)} genes "
        f"(fraction expressing >= {min_frac_expressing})."
    )

    logging.info("Computing correlations...")
    res = corr.get_corr_df(
        X_rna.select_columns(keep),
        X_ge.select_columns(keep),
        genes[keep],
        n_jobs=8,
    )
    utils.log_peak_memory("computing chunked Spearman correlations")
    res.to_csv(res_path, index=False)
    logging.info(f"Saved Spearman results: {res_path}")

    stats = stats.merge(res, on="gene", how="left")
    corr_with_filter = res.merge(filter_stats, on="gene", how="left")
    notebook_corr = corr_with_filter.rename(columns={
        "spearman_rho": "spearman_r",
        "corr_mean_umi": "mean_umi",
        "corr_frac_expressing": "frac_expressing",
    })
    notebook_corr_path = utils.table_path(out_dir, "atac_rna_spearman_all_genes.csv")
    notebook_corr[[
        "gene",
        "spearman_r",
        "mean_umi",
        "frac_expressing",
        "pval",
        "qval_bh",
        "abs_rho",
    ]].to_csv(notebook_corr_path, index=False)
    logging.info(f"Saved notebook-style Spearman table: {notebook_corr_path}")

    stats_path = utils.table_path(out_dir, "gene_stats.csv")
    stats.to_csv(stats_path, index=False)
    logging.info(f"Saved: {stats_path} (RNA counts source: {rna_source})")

    overview_path = utils.fig_path(out_dir, "atac_rna_correlation_overview.png")
    logging.info(f"Saving correlation overview to {overview_path}")
    pl.plot_correlation_overview(corr_with_filter, overview_path)

    report_genes = pl.selected_report_genes(genes_of_interest, genes, res)
    logging.info("Writing spatial expression reports...")
    pl.write_spatial_expression_reports(
        out_dir=out_dir,
        rna=rna_sub,
        ge=ge_sub,
        genes=genes,
        X_rna=X_rna,
        X_ge=X_ge,
        report_genes=report_genes,
    )
    logging.info("Writing spatial cluster reports...")
    pl.write_spatial_cluster_reports(out_dir, rna_sub, ge_sub)
    logging.info("Writing per-cluster UMI reports...")
    pl.write_umi_reports(
        out_dir=out_dir,
        rna=rna_sub,
        genes=genes,
        X_counts=X_rna_counts,
        X_expr=X_rna,
        report_genes=report_genes,
    )

    logging.info("Writing per-cluster RNA/ATAC correlation outputs...")
    pl.write_cluster_correlation_outputs(
        out_dir=out_dir,
        rna=rna_sub,
        genes=genes,
        X_rna=X_rna,
        X_ge=X_ge,
        corr_df=res,
        genes_of_interest=genes_of_interest,
    )

    bar_path = utils.fig_path(out_dir, "top_genes_bar.png")
    logging.info(f"Saving top correlated genes figure to {bar_path}")
    pl.plot_top_genes_bar(res, n=20, fdr_thresh=0.05, outpath=bar_path)

    volcano_path = utils.fig_path(out_dir, "corr_volcano.png")
    logging.info(f"Saving volcano to {volcano_path}")
    pl.plot_corr_volcano_broken(
        res,
        outpath=volcano_path,
        q_thresh=0.05,
        rho_thresh=0.1,
        y_low=(0, 300),       # bottom panel exactly 0–300
        y_high=(300, 311),   # top panel starts at 308; upper bound auto
        jitter_y=0.3,         # keep points from crossing the break
        top_pos_labels=10,
        top_neg_labels=10,
        title="Correlation volcano"
    )

    write_plots_artifact(
        out_dir=out_dir,
        data_path=results_dir.remote_path,
        genome=coverages_genome,
    )

    return LatchDir(out_dir, f"latch:///copro_integration_analysis/{project_name}")
