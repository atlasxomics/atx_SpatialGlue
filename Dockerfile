# Code-only build on top of a registered image.
#
# 0.0.82 already contains the CUDA and conda environments, R, ArchR and the mm39 packages,
# so this file only adds the rn8 BSgenome and refreshes the workflow code.
#
# If system, R or Python dependencies change, rebuild the full environment instead:
#   latch register . --dockerfile Dockerfile.full
# then point FROM below at the new image tag.
from 812206152185.dkr.ecr.us-west-2.amazonaws.com/13502_wf_init_glue_wf:0.0.82-30915f-wip-bf1ae9

# Custom rn8 (GRCr8, Ensembl 116) BSgenome; UCSC and Bioconductor have none.
run /usr/local/bin/R -e "options(timeout = 3600); utils::install.packages('https://github.com/atlasxomics/atx-common/releases/download/rn8-reference-v1.0.0/BSgenome.Rnorvegicus.ATX.rn8_1.0.0.tar.gz', repos = NULL, type = 'source'); stopifnot(requireNamespace('BSgenome.Rnorvegicus.ATX.rn8', quietly = TRUE))"

# Shared AtlasXomics utilities
run python -m pip install --no-cache-dir --no-deps https://github.com/atlasxomics/atx-common/archive/refs/tags/v0.2.0.tar.gz

# Drop the old image's workflow code so files deleted from wf/ don't linger.
run rm -rf /root/wf
copy . /root/

# Latch workflow registration metadata
# DO NOT CHANGE
arg tag
# DO NOT CHANGE
env FLYTE_INTERNAL_IMAGE $tag

workdir /root
