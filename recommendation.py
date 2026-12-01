"""Content-based and customer-history product recommendations."""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def prepare_product_catalog(products):
    """Normalize catalog fields and ensure recommendation inputs are present."""
    if products.empty:
        raise ValueError("No products are available for recommendations.")
    catalog = products.copy()
    aliases = {
        "ProductID": ("ProductID", "product_id"),
        "ProductName": ("ProductName", "product_name"),
        "Category": ("Category", "category"),
        "UnitPrice": ("UnitPrice", "ProductPrice", "price", "unit_price"),
        "Description": ("Description", "ProductDescription", "description"),
        "Rating": ("Rating", "ProductRating", "rating"),
    }
    for canonical, options in aliases.items():
        if canonical not in catalog.columns:
            match = next((name for name in options if name in catalog.columns), None)
            if match is not None:
                catalog = catalog.rename(columns={match: canonical})
    required = ["ProductID", "ProductName", "Category", "UnitPrice"]
    missing = [column for column in required if column not in catalog.columns]
    if missing:
        raise ValueError(f"Product catalog is missing required fields: {', '.join(missing)}.")
    if "Description" not in catalog:
        catalog["Description"] = ""
    if "Rating" not in catalog:
        catalog["Rating"] = np.nan
    catalog["ProductID"] = catalog["ProductID"].astype(str)
    catalog["ProductName"] = catalog["ProductName"].fillna("Unnamed product").astype(str).str.strip()
    catalog["Category"] = catalog["Category"].fillna("Uncategorized").astype(str).str.strip()
    catalog["Description"] = catalog["Description"].fillna("").astype(str)
    catalog.loc[catalog["ProductName"].eq(""), "ProductName"] = "Unnamed product"
    catalog.loc[catalog["Category"].eq(""), "Category"] = "Uncategorized"
    catalog["UnitPrice"] = pd.to_numeric(catalog["UnitPrice"], errors="coerce")
    catalog = catalog.dropna(subset=["UnitPrice"]).drop_duplicates("ProductID").reset_index(drop=True)
    if catalog.empty:
        raise ValueError("The product catalog has no products with valid prices.")
    catalog["ProductPrice"] = catalog["UnitPrice"].round(2)
    return catalog


def build_product_vectors(products):
    """Build TF-IDF vectors from product names, categories, and descriptions."""
    catalog = prepare_product_catalog(products)
    documents = (
        catalog["ProductName"].str.lower()
        + " "
        + catalog["Category"].str.lower()
        + " "
        + catalog["Description"].str.lower()
    )
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=12000)
    matrix = vectorizer.fit_transform(documents)
    return catalog, vectorizer, matrix


def recommend_similar_products(product_id, products, limit=5, vectors=None):
    """Return the most similar other products with calculated cosine scores."""
    if vectors is None:
        catalog, _, matrix = build_product_vectors(products)
    else:
        catalog, matrix = vectors
    matches = np.flatnonzero(catalog["ProductID"].eq(str(product_id)).to_numpy())
    if len(matches) == 0:
        raise ValueError(f"Product '{product_id}' was not found in the recommendation catalog.")
    source_index = int(matches[0])
    scores = cosine_similarity(matrix[source_index], matrix).ravel()
    scores[source_index] = -1
    ranked = np.argsort(scores)[::-1]
    rows = []
    source = catalog.iloc[source_index]
    for index in ranked:
        if scores[index] < 0:
            continue
        product = catalog.iloc[index]
        shared_category = product["Category"] == source["Category"]
        reason = (
            f"Matches the {source['Category']} category and shares descriptive product features."
            if shared_category
            else "Shares product-name or description terms with your selected item."
        )
        rows.append(
            {
                "ProductID": product["ProductID"],
                "ProductName": product["ProductName"],
                "Category": product["Category"],
                "ProductPrice": product["ProductPrice"],
                "SimilarityScore": float(scores[index]),
                "RecommendationReason": reason,
            }
        )
        if len(rows) >= limit:
            break
    return pd.DataFrame(rows)


def recommend_for_customer(customer_id, transactions, products, limit=5, vectors=None):
    """Recommend unseen products similar to items in a customer's purchase history."""
    if vectors is None:
        catalog, _, matrix = build_product_vectors(products)
    else:
        catalog, matrix = vectors
    history = transactions[transactions["CustomerID"].astype(str).eq(str(customer_id))]
    if history.empty:
        raise ValueError(f"No purchase history was found for customer '{customer_id}'.")
    quantities = history.groupby("ProductID")["Quantity"].sum()
    product_positions = {product_id: index for index, product_id in enumerate(catalog["ProductID"])}
    purchased = [(product_positions[str(product_id)], float(quantity)) for product_id, quantity in quantities.items()
                 if str(product_id) in product_positions]
    if not purchased:
        raise ValueError("The customer's purchase history does not match any available catalog products.")
    profile = sum(matrix[index] * weight for index, weight in purchased)
    scores = cosine_similarity(profile, matrix).ravel()
    purchased_ids = {catalog.iloc[index]["ProductID"] for index, _ in purchased}
    recommendations = []
    for index in np.argsort(scores)[::-1]:
        product = catalog.iloc[index]
        if product["ProductID"] in purchased_ids:
            continue
        recommendations.append(
            {
                "ProductID": product["ProductID"],
                "ProductName": product["ProductName"],
                "Category": product["Category"],
                "ProductPrice": product["ProductPrice"],
                "SimilarityScore": float(scores[index]),
                "RecommendationReason": (
                    "Based on similarity to products in this customer's purchase history."
                ),
            }
        )
        if len(recommendations) >= limit:
            break
    return pd.DataFrame(recommendations)
