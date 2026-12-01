"""ShopSense AI: customer segmentation and product recommendation dashboard."""

import io
import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st
from matplotlib.patches import Circle, FancyBboxPatch

from src.clustering import (
    MODEL_DIR,
    MODEL_PATH,
    SCALER_PATH,
    cluster_customers,
    load_saved_models,
)
from src.data_generator import generate_sample_data
from src.evaluation import cluster_cohesion, evaluate_rfm
from src.preprocessing import preprocess_transactions, validate_required_columns
from src.recommendation import (
    build_product_vectors,
    prepare_product_catalog,
    recommend_for_customer,
    recommend_similar_products,
)
from src.rfm_analysis import calculate_rfm


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
PRODUCT_COLORS = ["#6C63FF", "#28C2FF", "#44D7B6", "#FFB454", "#FF6B8A", "#9274FF"]
PERSONA_DESCRIPTIONS = {
    "Champions": "Recent, frequent and high-value shoppers: reward them and encourage advocacy.",
    "Loyal Customers": "Consistent repeat buyers: strengthen loyalty with relevant cross-sells.",
    "Potential Loyalists": "Recently active customers with growth potential: nurture their second purchase.",
    "At Risk": "Previously valuable customers with a longer purchase gap: win them back with care.",
    "Hibernating": "Low recent activity and lower historical value: use low-cost reactivation campaigns.",
}

st.set_page_config(
    page_title="ShopSense AI",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def ensure_sample_files():
    required = [
        DATA_DIR / "customers.csv",
        DATA_DIR / "products.csv",
        DATA_DIR / "transactions.csv",
    ]
    if not all(path.exists() for path in required):
        generate_sample_data(DATA_DIR)
    if not MODEL_PATH.exists() or not SCALER_PATH.exists():
        sample = pd.read_csv(DATA_DIR / "transactions.csv")
        cleaned, _ = preprocess_transactions(sample)
        rfm = calculate_rfm(cleaned)
        cluster_customers(rfm, n_clusters=5, persist=True)
    logo_path = ROOT / "assets" / "logo.png"
    if not logo_path.exists():
        logo_path.parent.mkdir(parents=True, exist_ok=True)
        figure, axis = plt.subplots(figsize=(2, 2), dpi=128)
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.axis("off")
        axis.add_patch(
            FancyBboxPatch(
                (0.06, 0.06),
                0.88,
                0.88,
                boxstyle="round,pad=0.02,rounding_size=0.22",
                linewidth=0,
                facecolor="#6158ed",
            )
        )
        axis.add_patch(Circle((0.72, 0.75), 0.22, color="#28c2ff", alpha=0.85))
        axis.text(
            0.48,
            0.48,
            "S",
            ha="center",
            va="center",
            color="white",
            fontsize=76,
            fontweight="bold",
            fontfamily="DejaVu Sans",
        )
        figure.savefig(logo_path, transparent=True, bbox_inches="tight", pad_inches=0.01)
        plt.close(figure)


@st.cache_data(show_spinner=False)
def load_sample_data():
    customers = pd.read_csv(DATA_DIR / "customers.csv", parse_dates=["SignupDate"])
    products = pd.read_csv(DATA_DIR / "products.csv")
    transactions = pd.read_csv(DATA_DIR / "transactions.csv")
    return customers, products, transactions


@st.cache_resource(show_spinner=False)
def load_sample_model_artifacts():
    return load_saved_models()


@st.cache_data(show_spinner="Preparing customer analytics...")
def analyze_transactions(raw_transactions, use_sample_model=False):
    cleaned, quality_report = preprocess_transactions(raw_transactions)
    rfm = calculate_rfm(cleaned)
    model = scaler = None
    persisted_model, persisted_scaler = (None, None)
    if use_sample_model:
        persisted_model, persisted_scaler = load_sample_model_artifacts()
        if persisted_model is not None and persisted_model.n_clusters <= len(rfm) - 1:
            model, scaler = persisted_model, persisted_scaler
    segmented, model, scaler, profiles = cluster_customers(
        rfm,
        n_clusters=5 if model is None else model.n_clusters,
        model=model,
        scaler=scaler,
        persist=use_sample_model and model is None,
    )
    return cleaned, rfm, segmented, model, scaler, profiles, quality_report


@st.cache_resource(show_spinner=False)
def get_product_vectors(products):
    catalog, _, matrix = build_product_vectors(products)
    return catalog, matrix


def product_catalog_for_transactions(transactions, sample_products):
    if st.session_state.get("use_uploaded_data") and st.session_state.get("uploaded_transactions") is not None:
        catalog = (
            transactions.groupby(["ProductID", "ProductName", "Category"], as_index=False)
            .agg(UnitPrice=("UnitPrice", "mean"))
        )
        catalog["Description"] = (
            catalog["ProductName"].fillna("").astype(str)
            + " "
            + catalog["Category"].fillna("").astype(str)
        )
        catalog["Rating"] = np.nan
        return prepare_product_catalog(catalog)
    return prepare_product_catalog(sample_products)


def render_kpi(column, label, value, note=None, color="#6C63FF"):
    detail = f'<div class="kpi-note">{note}</div>' if note else ""
    column.markdown(
        f"""
        <div class="kpi-card" style="--accent:{color}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {detail}
        </div>
        """,
        unsafe_allow_html=True,
    )


def chart_theme(fig, height=340):
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=42, b=14),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#D6DCEF", size=12),
        title_font=dict(size=16, color="#F6F7FB"),
        legend_title_text="",
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="rgba(165,178,211,0.12)", zeroline=False)
    return fig


def show_header(title, subtitle):
    st.markdown(f'<div class="page-eyebrow">SHOPSENSE AI / {title.upper()}</div>', unsafe_allow_html=True)
    st.title(title)
    st.caption(subtitle)


def show_overview(cleaned, segmented):
    show_header("Overview Dashboard", "A live view of customer value, purchasing patterns and product performance.")
    invoice_totals = cleaned.groupby("InvoiceNo")["TransactionAmount"].sum()
    segment_counts = segmented["Persona"].value_counts()
    top_persona = segment_counts.index[0] if not segment_counts.empty else "—"
    total_products = cleaned["ProductID"].nunique()
    kpi_columns = st.columns(6)
    values = [
        ("Total customers", f"{segmented['CustomerID'].nunique():,}", "Unique shoppers", PRODUCT_COLORS[0]),
        ("Total products", f"{total_products:,}", "In current catalog", PRODUCT_COLORS[1]),
        ("Total orders", f"{cleaned['InvoiceNo'].nunique():,}", "Distinct invoices", PRODUCT_COLORS[2]),
        ("Average order value", f"${invoice_totals.mean():,.2f}", "Revenue per order", PRODUCT_COLORS[3]),
        ("Customer segments", f"{segmented['Cluster'].nunique():,}", "Behavior-led clusters", PRODUCT_COLORS[4]),
        ("Top customer segment", top_persona, f"{segment_counts.iloc[0]:,} customers" if len(segment_counts) else "", PRODUCT_COLORS[5]),
    ]
    for column, (label, value, note, color) in zip(kpi_columns, values):
        render_kpi(column, label, value, note, color)

    revenue_by_customer = cleaned.groupby("CustomerID")["TransactionAmount"].sum().rename("Revenue")
    segment_revenue = segmented[["CustomerID", "Persona"]].merge(
        revenue_by_customer, on="CustomerID", how="left"
    )
    monthly_revenue = cleaned.assign(Month=cleaned["InvoiceDate"].dt.to_period("M").astype(str))
    monthly_revenue = monthly_revenue.groupby("Month", as_index=False)["TransactionAmount"].sum()
    product_sales = (
        cleaned.groupby(["ProductName", "Category"], as_index=False)
        .agg(Units=("Quantity", "sum"), Revenue=("TransactionAmount", "sum"))
        .nlargest(10, "Units")
        .sort_values("Units")
    )

    left, right = st.columns(2)
    with left:
        counts = segmented["Persona"].value_counts().rename_axis("Persona").reset_index(name="Customers")
        fig = px.pie(
            counts,
            values="Customers",
            names="Persona",
            hole=0.62,
            color_discrete_sequence=PRODUCT_COLORS,
            title="Customer segment distribution",
        )
        fig.update_traces(textposition="inside", textinfo="percent")
        st.plotly_chart(chart_theme(fig, 340), width="stretch")
    with right:
        by_persona = segment_revenue.groupby("Persona", as_index=False)["Revenue"].sum().sort_values("Revenue")
        fig = px.bar(
            by_persona,
            x="Revenue",
            y="Persona",
            orientation="h",
            title="Revenue by customer segment",
            color="Persona",
            color_discrete_sequence=PRODUCT_COLORS,
        )
        st.plotly_chart(chart_theme(fig, 340), width="stretch")

    left, right = st.columns(2)
    with left:
        frequency = segmented.groupby("Frequency").size().reset_index(name="Customers")
        fig = px.bar(
            frequency,
            x="Frequency",
            y="Customers",
            title="Customer purchase frequency",
            color_discrete_sequence=[PRODUCT_COLORS[1]],
        )
        fig.update_xaxes(title="Distinct orders per customer")
        st.plotly_chart(chart_theme(fig), width="stretch")
    with right:
        fig = px.line(
            monthly_revenue,
            x="Month",
            y="TransactionAmount",
            markers=True,
            title="Monthly revenue trend",
            color_discrete_sequence=[PRODUCT_COLORS[0]],
        )
        fig.update_yaxes(title="Revenue ($)")
        st.plotly_chart(chart_theme(fig), width="stretch")

    left, right = st.columns(2)
    with left:
        fig = px.bar(
            product_sales,
            x="Units",
            y="ProductName",
            color="Category",
            orientation="h",
            title="Top selling products",
            color_discrete_sequence=PRODUCT_COLORS,
            hover_data={"Revenue": ":$,.2f"},
        )
        st.plotly_chart(chart_theme(fig, 380), width="stretch")
    with right:
        fig = px.scatter(
            segmented,
            x="Recency",
            y="Monetary",
            color="Persona",
            size="Frequency",
            hover_name="CustomerID",
            title="RFM customer analysis",
            color_discrete_sequence=PRODUCT_COLORS,
            labels={"Recency": "Recency (days)", "Monetary": "Lifetime spend ($)"},
        )
        st.plotly_chart(chart_theme(fig, 380), width="stretch")


def show_segmentation(segmented, profiles, model):
    show_header(
        "Customer Segmentation",
        "RFM features are log-transformed, standardized and clustered; personas are inferred from cluster behavior.",
    )
    st.markdown(
        f'<div class="callout"><strong>Model ready</strong> · {model.n_clusters} clusters · '
        f'K-Means with reproducible random state · Log-scaled Recency, Frequency and Monetary</div>',
        unsafe_allow_html=True,
    )
    persona_frame = profiles.copy()
    persona_frame["Behavior"] = persona_frame["Persona"].map(PERSONA_DESCRIPTIONS)
    st.subheader("Cluster behavior profiles")
    st.dataframe(
        persona_frame.rename(
            columns={
                "Cluster": "Cluster number",
                "Recency": "Median recency (days)",
                "Frequency": "Median orders",
                "Monetary": "Median spend ($)",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    st.subheader("Customer assignments")
    st.dataframe(
        segmented[["CustomerID", "Recency", "Frequency", "Monetary", "Cluster", "Persona"]].sort_values(
            ["Persona", "Monetary"], ascending=[True, False]
        ),
        width="stretch",
        hide_index=True,
    )


def show_customer_analytics(segmented):
    show_header("Customer Analytics", "Explore customer-level RFM behavior and compare the discovered clusters.")
    personas = ["All segments"] + sorted(segmented["Persona"].dropna().unique().tolist())
    selected = st.selectbox("Filter by customer persona", personas)
    filtered = segmented if selected == "All segments" else segmented[segmented["Persona"].eq(selected)]
    st.caption(f"Showing {len(filtered):,} of {len(segmented):,} customers")

    left, right = st.columns(2)
    with left:
        fig = px.scatter(
            filtered,
            x="Recency",
            y="Frequency",
            size="Monetary",
            color="Persona",
            hover_name="CustomerID",
            title="RFM scatter plot",
            color_discrete_sequence=PRODUCT_COLORS,
            labels={"Recency": "Recency (days)", "Frequency": "Distinct orders", "Monetary": "Spend ($)"},
        )
        st.plotly_chart(chart_theme(fig), width="stretch")
    with right:
        fig = px.pie(
            filtered.groupby("Persona").size().reset_index(name="Customers"),
            names="Persona",
            values="Customers",
            hole=0.55,
            title="Cluster distribution",
            color_discrete_sequence=PRODUCT_COLORS,
        )
        st.plotly_chart(chart_theme(fig), width="stretch")

    fig = px.scatter_3d(
        filtered,
        x="Recency",
        y="Frequency",
        z="Monetary",
        color="Persona",
        hover_name="CustomerID",
        title="3D customer segmentation",
        color_discrete_sequence=PRODUCT_COLORS,
        labels={"Recency": "Recency (days)", "Frequency": "Orders", "Monetary": "Spend ($)"},
    )
    fig.update_layout(
        height=540,
        margin=dict(l=0, r=0, t=46, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#D6DCEF"),
    )
    st.plotly_chart(fig, width="stretch")

    left, right = st.columns(2)
    with left:
        fig = px.box(
            filtered,
            x="Persona",
            y="Monetary",
            color="Persona",
            title="Monetary value by customer persona",
            color_discrete_sequence=PRODUCT_COLORS,
        )
        st.plotly_chart(chart_theme(fig), width="stretch")
    with right:
        fig = px.box(
            filtered,
            x="Persona",
            y="Frequency",
            color="Persona",
            title="Purchase frequency by customer persona",
            color_discrete_sequence=PRODUCT_COLORS,
        )
        st.plotly_chart(chart_theme(fig), width="stretch")

    st.subheader("Customer RFM detail")
    st.dataframe(
        filtered[["CustomerID", "Recency", "Frequency", "Monetary", "Cluster", "Persona"]],
        width="stretch",
        hide_index=True,
    )


def show_recommendations(cleaned, products, segmented):
    show_header(
        "Product Recommendation Engine",
        "TF-IDF content matching and cosine similarity power catalog discovery and customer-specific suggestions.",
    )
    catalog, matrix = get_product_vectors(products)
    product_label = st.selectbox(
        "Choose a product to find similar items",
        catalog["ProductID"].tolist(),
        format_func=lambda product_id: (
            f"{catalog.loc[catalog['ProductID'].eq(product_id), 'ProductName'].iloc[0]} "
            f"· {catalog.loc[catalog['ProductID'].eq(product_id), 'Category'].iloc[0]}"
        ),
    )
    if st.button("Recommend similar products", type="primary"):
        results = recommend_similar_products(
            product_label, catalog, limit=5, vectors=(catalog, matrix)
        )
        st.session_state["similar_product_results"] = results
        st.session_state["similar_product_source"] = product_label
    if st.session_state.get("similar_product_source") == product_label:
        recommendations = st.session_state.get("similar_product_results")
        if recommendations is not None and not recommendations.empty:
            st.subheader("Top similar products")
            st.dataframe(
                recommendations.rename(
                    columns={
                        "ProductName": "Product name",
                        "Category": "Category",
                        "ProductPrice": "Price ($)",
                        "SimilarityScore": "Similarity score",
                        "RecommendationReason": "Why this is recommended",
                    }
                ).drop(columns=["ProductID"]),
                width="stretch",
                hide_index=True,
                column_config={"Similarity score": st.column_config.ProgressColumn("Similarity score", min_value=0, max_value=1, format="%.3f")},
            )
        else:
            st.info("There are no other products in the catalog to recommend.")

    st.divider()
    st.subheader("Personalized customer recommendations")
    customer_ids = sorted(segmented["CustomerID"].astype(str).unique())
    customer_id = st.selectbox("Choose a customer", customer_ids, key="recommendation_customer")
    if st.button("Build customer recommendations", type="secondary"):
        results = recommend_for_customer(
            customer_id, cleaned, catalog, limit=5, vectors=(catalog, matrix)
        )
        st.session_state["customer_product_results"] = results
        st.session_state["customer_product_source"] = customer_id
    if st.session_state.get("customer_product_source") == customer_id:
        recommendations = st.session_state.get("customer_product_results")
        if recommendations is not None and not recommendations.empty:
            st.dataframe(
                recommendations.rename(
                    columns={
                        "ProductName": "Product name",
                        "Category": "Category",
                        "ProductPrice": "Price ($)",
                        "SimilarityScore": "Similarity score",
                        "RecommendationReason": "Why this is recommended",
                    }
                ).drop(columns=["ProductID"]),
                width="stretch",
                hide_index=True,
                column_config={"Similarity score": st.column_config.ProgressColumn("Similarity score", min_value=0, max_value=1, format="%.3f")},
            )
        else:
            st.info("This customer has already purchased every product in the catalog.")


def show_model_evaluation(rfm, segmented, model, scaler):
    show_header(
        "Model Evaluation",
        "Compare candidate K-Means models using measured inertia, silhouette quality and within-cluster spread.",
    )
    max_k = min(10, len(rfm) - 1)
    if max_k < 2:
        st.error("At least three customers are required for cluster evaluation.")
        return
    evaluation = evaluate_rfm(rfm, max_k=max_k)
    metrics = evaluation["metrics"]
    selected_row = metrics.loc[metrics["K"].eq(model.n_clusters)].iloc[0] if model.n_clusters in metrics["K"].values else None
    score = selected_row["Silhouette"] if selected_row is not None else evaluation["selected_silhouette"]

    metric_columns = st.columns(3)
    render_kpi(metric_columns[0], "Silhouette score", f"{score:.3f}", "Higher indicates better separation", PRODUCT_COLORS[0])
    render_kpi(metric_columns[1], "Model inertia", f"{model.inertia_:,.1f}", "Within-cluster squared distance", PRODUCT_COLORS[1])
    render_kpi(metric_columns[2], "Suggested cluster count", str(evaluation["selected_k"]), f"Elbow estimate: K = {evaluation['elbow_k']}", PRODUCT_COLORS[2])

    left, right = st.columns(2)
    with left:
        fig = px.line(
            metrics,
            x="K",
            y="Inertia",
            markers=True,
            title="Elbow method · Inertia by K",
            color_discrete_sequence=[PRODUCT_COLORS[0]],
        )
        fig.add_vline(x=evaluation["elbow_k"], line_dash="dash", line_color="#FFB454")
        st.plotly_chart(chart_theme(fig), width="stretch")
    with right:
        fig = px.line(
            metrics,
            x="K",
            y="Silhouette",
            markers=True,
            title="Silhouette score by cluster count",
            color_discrete_sequence=[PRODUCT_COLORS[1]],
        )
        fig.add_vline(x=evaluation["silhouette_k"], line_dash="dash", line_color="#44D7B6")
        st.plotly_chart(chart_theme(fig), width="stretch")

    st.markdown(
        f'<div class="callout">The strongest silhouette score occurs at <strong>K = '
        f'{evaluation["silhouette_k"]}</strong>; the largest normalized elbow bend is at '
        f'<strong>K = {evaluation["elbow_k"]}</strong>. The suggested K is chosen by silhouette '
        f'separation, while the elbow curve provides a diminishing-returns cross-check. '
        f'The dashboard assignments currently use <strong>K = {model.n_clusters}</strong>.</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Cluster distribution")
    distribution = segmented.groupby(["Cluster", "Persona"]).size().reset_index(name="Customers")
    fig = px.bar(
        distribution,
        x="Cluster",
        y="Customers",
        color="Persona",
        barmode="stack",
        title="Customers assigned to each cluster",
        color_discrete_sequence=PRODUCT_COLORS,
    )
    st.plotly_chart(chart_theme(fig), width="stretch")

    st.subheader("Cluster cohesion analysis")
    cohesion = cluster_cohesion(segmented, model, scaler)
    st.dataframe(
        cohesion.rename(
            columns={
                "Cluster": "Cluster",
                "Customers": "Customers",
                "MeanDistance": "Mean distance to centroid",
                "MedianDistance": "Median distance",
                "MaxDistance": "Maximum distance",
                "Recency": "Median recency (days)",
                "Frequency": "Median orders",
                "Monetary": "Median spend ($)",
            }
        ).round(3),
        width="stretch",
        hide_index=True,
    )
    st.caption("Lower distance-to-centroid values indicate tighter groups in standardized log-RFM space.")
    profile_values = segmented.groupby("Persona")[["Recency", "Frequency", "Monetary"]].median()
    profile_zscores = profile_values.apply(
        lambda values: (values - values.mean()) / values.std(ddof=0) if values.std(ddof=0) else values * 0
    )
    profile_zscores["Recency"] *= -1
    st.subheader("Relative customer profile")
    st.caption("Feature values are standardized across personas; higher recency score means more recently active.")
    figure, axis = plt.subplots(figsize=(8, max(2.5, len(profile_zscores) * 0.65)))
    sns.heatmap(
        profile_zscores,
        annot=True,
        fmt=".2f",
        center=0,
        cmap="vlag",
        linewidths=0.6,
        linecolor="#18233a",
        cbar_kws={"label": "Relative standardized value"},
        ax=axis,
    )
    axis.set_xlabel("RFM metric")
    axis.set_ylabel("Customer persona")
    figure.patch.set_facecolor("#111a2e")
    axis.set_facecolor("#111a2e")
    axis.tick_params(colors="#D6DCEF")
    axis.xaxis.label.set_color("#D6DCEF")
    axis.yaxis.label.set_color("#D6DCEF")
    st.pyplot(figure, width="stretch")
    plt.close(figure)
    with st.expander("Detailed candidate model metrics"):
        st.dataframe(metrics.round(4), width="stretch", hide_index=True)


def show_dataset_management(cleaned, segmented, report, sample_transactions):
    show_header(
        "Dataset Management",
        "Upload a transaction CSV, validate its structure and use the cleaned data across every dashboard page.",
    )
    st.markdown(
        "Required columns: `CustomerID`, `InvoiceNo`, `InvoiceDate`, `ProductID`, `ProductName`, "
        "`Category`, `Quantity`, `UnitPrice`."
    )
    uploaded_file = st.file_uploader("Upload transaction data (CSV)", type=["csv"], key="dataset_upload")
    if uploaded_file is not None:
        content = uploaded_file.getvalue()
        fingerprint = hashlib.sha256(content).hexdigest()
        if fingerprint != st.session_state.get("uploaded_file_fingerprint"):
            try:
                uploaded_raw = pd.read_csv(io.BytesIO(content))
                validate_required_columns(uploaded_raw)
                cleaned_upload, _ = preprocess_transactions(uploaded_raw)
                if cleaned_upload.empty:
                    raise ValueError("The CSV contains no valid transaction rows after cleaning.")
            except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as error:
                st.session_state["dataset_upload_error"] = str(error)
            else:
                st.session_state["uploaded_transactions"] = uploaded_raw
                st.session_state["uploaded_file_fingerprint"] = fingerprint
                st.session_state["use_uploaded_data"] = True
                st.session_state["dataset_upload_error"] = None
                st.session_state["dataset_upload_message"] = (
                    f"Validated {len(uploaded_raw):,} transaction rows. The upload is now active across the app."
                )
                st.rerun()

    upload_error = st.session_state.get("dataset_upload_error")
    upload_message = st.session_state.get("dataset_upload_message")
    if upload_error:
        st.error(f"Could not use this CSV: {upload_error}")
    elif upload_message:
        st.success(upload_message)

    uploaded = st.session_state.get("uploaded_transactions")
    if uploaded is not None:
        if st.button("Switch back to sample data", type="secondary"):
            st.session_state["use_uploaded_data"] = False
            st.rerun()
        st.subheader("Uploaded data preview")
        st.dataframe(uploaded.head(15), width="stretch", hide_index=True)
        st.caption(f"Uploaded dimensions: {uploaded.shape[0]:,} rows × {uploaded.shape[1]:,} columns")
    else:
        st.info("No upload is active; the generated sample dataset is in use.")
        st.subheader("Sample data preview")
        st.dataframe(sample_transactions.head(15), width="stretch", hide_index=True)
    st.caption(
        f"Active cleaned dataset: {len(cleaned):,} transaction rows × {cleaned.shape[1]:,} columns · "
        f"{cleaned['CustomerID'].nunique():,} customers · {cleaned['ProductID'].nunique():,} products"
    )

    st.subheader("Current dataset quality")
    quality_columns = st.columns(4)
    render_kpi(quality_columns[0], "Source rows", f"{report['input_rows']:,}", color=PRODUCT_COLORS[0])
    render_kpi(quality_columns[1], "Clean rows", f"{report['clean_rows']:,}", color=PRODUCT_COLORS[1])
    render_kpi(quality_columns[2], "Duplicate rows removed", f"{report['duplicate_rows_removed']:,}", color=PRODUCT_COLORS[2])
    render_kpi(
        quality_columns[3],
        "Rows removed for invalid values",
        f"{report['rows_missing_required_fields_removed'] + report['invalid_date_or_numeric_rows_removed'] + report['non_positive_quantity_or_price_rows_removed'] + report['rows_with_empty_identifiers_removed']:,}",
        color=PRODUCT_COLORS[3],
    )
    with st.expander("Cleaning details"):
        st.json(report)

    st.subheader("Processed transactions")
    st.dataframe(cleaned.head(20), width="stretch", hide_index=True)
    st.subheader("Generated customer RFM and segment report")
    st.dataframe(
        segmented[["CustomerID", "Recency", "Frequency", "Monetary", "Cluster", "Persona"]],
        width="stretch",
        hide_index=True,
    )
    customers_csv = segmented.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download processed customer report",
        data=customers_csv,
        file_name="shopsense_customer_segments.csv",
        mime="text/csv",
        type="primary",
    )
    transactions_csv = cleaned.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download cleaned transactions",
        data=transactions_csv,
        file_name="shopsense_clean_transactions.csv",
        mime="text/csv",
    )


def main():
    ensure_sample_files()
    _, sample_products, sample_transactions = load_sample_data()

    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
        :root { --ink:#f6f7fb; --muted:#9ba8c4; --panel:#111a2e; --line:rgba(166,181,215,.12); }
        html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
        .stApp { background:radial-gradient(ellipse at 85% -10%,rgba(108,99,255,.15),transparent 40%),#0a1020; color:var(--ink); }
        [data-testid="stSidebar"] { background:linear-gradient(180deg,#111a2e 0%,#0d1426 100%); border-right:1px solid var(--line); }
        [data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3 { font-family:'Manrope',sans-serif; }
        h1,h2,h3 { font-family:'Manrope',sans-serif !important; letter-spacing:-.03em; }
        h1 { font-size:2rem !important; }
        [data-testid="stMetric"] { background:#111a2e; border:1px solid var(--line); border-radius:14px; padding:16px; }
        .kpi-card { background:linear-gradient(145deg,#141e35,#10172a); border:1px solid var(--line); border-top:2px solid var(--accent); border-radius:15px; padding:17px 16px 15px; min-height:112px; box-shadow:0 12px 30px rgba(0,0,0,.12); }
        .kpi-label { color:#9ba8c4; font-size:.75rem; font-weight:600; text-transform:uppercase; letter-spacing:.075em; }
        .kpi-value { color:#f6f7fb; font-family:'Manrope',sans-serif; font-size:1.55rem; font-weight:800; margin-top:9px; line-height:1.15; overflow-wrap:anywhere; }
        .kpi-note { color:#7f8eab; font-size:.75rem; margin-top:7px; }
        .page-eyebrow { color:#8c86ff; font-size:.7rem; font-weight:700; letter-spacing:.16em; margin:4px 0 3px; }
        .callout { background:linear-gradient(100deg,rgba(108,99,255,.14),rgba(40,194,255,.06)); border:1px solid rgba(108,99,255,.24); border-radius:12px; padding:13px 16px; margin:8px 0 20px; color:#cbd4e9; }
        [data-testid="stDataFrame"], [data-testid="stPlotlyChart"] { border:1px solid var(--line); border-radius:13px; overflow:hidden; }
        [data-testid="stFileUploader"] { background:#111a2e; border:1px dashed rgba(108,99,255,.5); border-radius:13px; padding:8px; }
        button[kind="primary"] { background:linear-gradient(95deg,#6258ed,#397ce8); border:0; }
        button[kind="primary"]:hover { border:0; filter:brightness(1.12); }
        hr { border-color:var(--line); }
        </style>
        """,
        unsafe_allow_html=True,
    )

    uploaded = st.session_state.get("uploaded_transactions")
    if "use_uploaded_data" not in st.session_state:
        st.session_state["use_uploaded_data"] = False

    with st.sidebar:
        st.markdown("## 🛍️ ShopSense AI")
        st.caption("CUSTOMER INTELLIGENCE")
        st.markdown("---")
        if uploaded is not None:
            st.checkbox("Use uploaded dataset", key="use_uploaded_data")
        page = st.radio(
            "Workspace",
            [
                "Overview Dashboard",
                "Customer Segmentation",
                "Customer Analytics",
                "Product Recommendations",
                "Model Evaluation",
                "Dataset Management",
            ],
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.markdown("**Intelligence stack**")
        st.caption("RFM · K-Means · TF-IDF · Cosine similarity")
        if st.session_state.get("use_uploaded_data") and uploaded is not None:
            st.success("Active source: uploaded CSV")
        else:
            st.info("Active source: sample dataset")
        if (ROOT / "assets" / "logo.png").exists():
            st.image(str(ROOT / "assets" / "logo.png"), width=115)

    use_uploaded = st.session_state.get("use_uploaded_data", False) and uploaded is not None
    source_transactions = uploaded if use_uploaded else sample_transactions
    try:
        cleaned, rfm, segmented, model, scaler, profiles, quality_report = analyze_transactions(
            source_transactions,
            use_sample_model=not use_uploaded,
        )
    except (ValueError, KeyError, TypeError) as error:
        st.error(f"Unable to prepare analytics: {error}")
        st.info("Review the uploaded CSV's required columns, values and dates in Dataset Management.")
        return

    try:
        products = product_catalog_for_transactions(cleaned, sample_products)
    except ValueError as error:
        st.error(f"Product recommendations are unavailable: {error}")
        products = prepare_product_catalog(sample_products)

    st.markdown(
        '<div style="color:#9ba8c4;font-size:.82rem;margin:0 0 10px">Intelligent Customer Segmentation & Product Recommendation Platform</div>',
        unsafe_allow_html=True,
    )
    if page == "Overview Dashboard":
        show_overview(cleaned, segmented)
    elif page == "Customer Segmentation":
        show_segmentation(segmented, profiles, model)
    elif page == "Customer Analytics":
        show_customer_analytics(segmented)
    elif page == "Product Recommendations":
        show_recommendations(cleaned, products, segmented)
    elif page == "Model Evaluation":
        show_model_evaluation(rfm, segmented, model, scaler)
    else:
        show_dataset_management(
            cleaned, segmented, quality_report, sample_transactions
        )


if __name__ == "__main__":
    main()
