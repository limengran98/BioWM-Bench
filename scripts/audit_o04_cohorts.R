# Summarize the author-annotated Figure 1 cells by well hash.
args <- commandArgs(trailingOnly = TRUE)
if (!length(args) %in% 2:3) {
  stop(paste("Usage: Rscript scripts/audit_o04_cohorts.R",
             "<author RDS.gz> <well counts.csv> [cell index.tsv]"))
}

# GEO wrapped the already gzip-compressed RDS in a second gzip layer.
connection <- gzcon(gzfile(args[1], open = "rb"))
dataset <- readRDS(connection)
close(connection)

annotations <- attr(dataset, "colData", exact = TRUE)
fields <- attr(annotations, "listData", exact = TRUE)
keys <- c("experiment", "ascl1_days", "days_on", "days_off", "plate", "well", "top_oligo")
if (!all(keys %in% names(fields))) {
  stop("The author annotation is missing time or well fields")
}
groups <- as.data.frame(fields[keys])
cell_id <- attr(annotations, "rownames", exact = TRUE)
required <- c("experiment", "ascl1_days", "plate", "top_oligo")
if (!nrow(groups) || length(cell_id) != nrow(groups) ||
    anyNA(cell_id) || anyDuplicated(cell_id) || any(!nzchar(cell_id)) ||
    anyNA(groups[required]) || any(!nzchar(as.character(groups$top_oligo)))) {
  stop("Incomplete well mapping or invalid cell identifiers")
}
well_counts <- unique(groups)
well_id <- well_counts[!is.na(well_counts$well), c("plate", "well")]
if (anyDuplicated(well_counts$top_oligo) || anyDuplicated(well_id)) {
  stop("At least one well appears under multiple times or annotations")
}
counts <- table(groups$top_oligo)
well_counts$cells <- as.integer(counts[as.character(well_counts$top_oligo)])
order_by <- with(well_counts, order(experiment, ascl1_days, plate, top_oligo))
write.csv(well_counts[order_by, ], args[2], row.names = FALSE)

if (length(args) == 3L) {
  cell_index <- data.frame(cell = cell_id, groups[c("experiment", "ascl1_days", "top_oligo")],
                           n.umi = fields[["n.umi"]])
  write.table(cell_index, args[3], sep = "\t", row.names = FALSE)
}
