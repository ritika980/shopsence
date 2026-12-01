"""Reproducible sample e-commerce data generation."""

from pathlib import Path

import numpy as np
import pandas as pd


CATEGORIES = {
    "Electronics": ["Audio", "Mobile", "Computer", "Accessories"],
    "Home & Kitchen": ["Kitchen", "Decor", "Storage", "Appliances"],
    "Fashion": ["Clothing", "Shoes", "Bags", "Accessories"],
    "Beauty": ["Skincare", "Haircare", "Makeup", "Wellness"],
    "Sports": ["Fitness", "Outdoor", "Cycling", "Training"],
    "Books": ["Fiction", "Business", "Children", "Technology"],
}

_PRODUCT_WORDS = {
    "Electronics": ["Wireless", "Smart", "Portable", "Digital", "Pro"],
    "Home & Kitchen": ["Modern", "Essential", "Compact", "Classic", "Premium"],
    "Fashion": ["Everyday", "Urban", "Tailored", "Comfort", "Signature"],
    "Beauty": ["Nourishing", "Gentle", "Radiant", "Botanical", "Daily"],
    "Sports": ["Active", "Trail", "Performance", "Training", "Endurance"],
    "Books": ["Complete", "Practical", "Essential", "Illustrated", "Modern"],
}

_PRODUCT_TYPES = {
    "Electronics": ["Headphones", "Phone Stand", "Keyboard", "Speaker", "Charger"],
    "Home & Kitchen": ["Cookware Set", "Storage Basket", "Table Lamp", "Water Bottle", "Organizer"],
    "Fashion": ["Jacket", "Sneakers", "Backpack", "Cotton Shirt", "Travel Bag"],
    "Beauty": ["Face Serum", "Moisturizer", "Shampoo", "Cleansing Balm", "Body Lotion"],
    "Sports": ["Yoga Mat", "Training Bands", "Running Bottle", "Fitness Gloves", "Trail Pack"],
    "Books": ["Field Guide", "Recipe Book", "Learning Journal", "Story Collection", "Reference Guide"],
}


def generate_sample_data(
    output_dir=None,
    seed=42,
    n_customers=650,
    n_products=120,
    n_orders=4200,
):
    """Create realistic, repeatable customer, product, and transaction CSV files."""
    rng = np.random.default_rng(seed)
    if output_dir is None:
        output_dir = Path(__file__).resolve().parents[1] / "data"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    customer_ids = [f"C{number:05d}" for number in range(1, n_customers + 1)]
    customers = pd.DataFrame(
        {
            "CustomerID": customer_ids,
            "Age": rng.integers(18, 75, size=n_customers),
            "Gender": rng.choice(["Female", "Male", "Non-binary"], n_customers, p=[0.49, 0.48, 0.03]),
            "City": rng.choice(
                ["New York", "Austin", "Chicago", "Seattle", "Boston", "Denver", "Atlanta", "Portland"],
                n_customers,
            ),
            "SignupDate": pd.Timestamp("2025-01-01")
            - pd.to_timedelta(rng.integers(30, 1200, size=n_customers), unit="D"),
        }
    )

    category_names = list(CATEGORIES)
    product_rows = []
    for product_number in range(1, n_products + 1):
        category = category_names[(product_number - 1) % len(category_names)]
        subcategory = rng.choice(CATEGORIES[category])
        name = f"{rng.choice(_PRODUCT_WORDS[category])} {rng.choice(_PRODUCT_TYPES[category])} {product_number:03d}"
        price = round(float(np.clip(rng.lognormal(mean=3.45, sigma=0.68), 5, 550)), 2)
        product_rows.append(
            {
                "ProductID": f"P{product_number:04d}",
                "ProductName": name,
                "Category": category,
                "Subcategory": subcategory,
                "UnitPrice": price,
                "Description": (
                    f"{name}, a {subcategory.lower()} product designed for everyday use. "
                    f"Explore practical {category.lower()} quality and thoughtful details."
                ),
                "Rating": round(float(rng.uniform(3.2, 5.0)), 1),
            }
        )
    products = pd.DataFrame(product_rows)

    behavior_names = np.array(["frequent", "high_spend", "occasional", "inactive", "new"])
    behavior_weights = np.array([0.24, 0.17, 0.31, 0.16, 0.12])
    customer_behavior = rng.choice(behavior_names, size=n_customers, p=behavior_weights)
    customer_behavior[0] = "frequent"
    customer_behavior[1] = "high_spend"
    customer_behavior[2] = "occasional"
    customer_behavior[3] = "inactive"
    customer_behavior[4] = "new"

    orders_per_customer = np.zeros(n_customers, dtype=int)
    behavior_indices = {
        "frequent": (5.0, 3.0),
        "high_spend": (3.0, 2.0),
        "occasional": (1.7, 1.0),
        "inactive": (2.4, 1.4),
        "new": (1.0, 0.5),
    }
    for index, behavior in enumerate(customer_behavior):
        shape, scale = behavior_indices[behavior]
        orders_per_customer[index] = max(1, int(rng.gamma(shape, scale)))
    # Keep every generated customer represented while maintaining the requested order count.
    while orders_per_customer.sum() < n_orders:
        index = int(rng.choice(np.flatnonzero(customer_behavior == "frequent")))
        orders_per_customer[index] += 1
    while orders_per_customer.sum() > n_orders:
        candidates = np.flatnonzero(orders_per_customer > 1)
        orders_per_customer[int(rng.choice(candidates))] -= 1

    category_preferences = rng.dirichlet(np.ones(len(category_names)) * 1.3, size=n_customers)
    behavior_recentness = {
        "frequent": (0.0, 0.55),
        "high_spend": (0.0, 0.65),
        "occasional": (0.08, 0.92),
        "inactive": (0.62, 1.0),
        "new": (0.0, 0.32),
    }
    reference_date = pd.Timestamp("2025-12-31")
    transaction_rows = []
    invoice_number = 1
    for customer_index, order_count in enumerate(orders_per_customer):
        behavior = customer_behavior[customer_index]
        minimum_age, maximum_age = behavior_recentness[behavior]
        lower_day = int(minimum_age * 364)
        upper_day = max(lower_day + 1, int(maximum_age * 364))
        order_days = np.sort(rng.integers(lower_day, upper_day + 1, size=order_count))
        for day in order_days:
            order_date = reference_date - pd.Timedelta(days=int(day))
            invoice_id = f"INV{invoice_number:07d}"
            invoice_number += 1
            line_count = int(rng.choice([1, 2, 3], p=[0.68, 0.25, 0.07]))
            chosen_categories = rng.choice(
                category_names,
                size=line_count,
                replace=True,
                p=category_preferences[customer_index],
            )
            chosen_product_indices = []
            for category in chosen_categories:
                options = np.flatnonzero(products["Category"].to_numpy() == category)
                chosen_product_indices.append(int(rng.choice(options)))
            for product_index in chosen_product_indices:
                product = products.iloc[product_index]
                quantity = int(
                    rng.choice([1, 2, 3, 4], p=[0.55, 0.29, 0.12, 0.04])
                )
                if behavior == "high_spend":
                    quantity = max(quantity, int(rng.choice([1, 2, 3], p=[0.35, 0.4, 0.25])))
                transaction_rows.append(
                    {
                        "CustomerID": customer_ids[customer_index],
                        "InvoiceNo": invoice_id,
                        "InvoiceDate": order_date + pd.Timedelta(minutes=int(rng.integers(0, 1440))),
                        "ProductID": product["ProductID"],
                        "ProductName": product["ProductName"],
                        "Category": product["Category"],
                        "Quantity": quantity,
                        "UnitPrice": product["UnitPrice"],
                    }
                )

    transactions = pd.DataFrame(transaction_rows)
    customers.to_csv(output_dir / "customers.csv", index=False, date_format="%Y-%m-%d")
    products.to_csv(output_dir / "products.csv", index=False)
    transactions.to_csv(output_dir / "transactions.csv", index=False, date_format="%Y-%m-%d %H:%M:%S")
    return customers, products, transactions


if __name__ == "__main__":
    customers_df, products_df, transactions_df = generate_sample_data()
    print(
        f"Generated {len(customers_df):,} customers, {len(products_df):,} products, "
        f"and {len(transactions_df):,} transaction lines."
    )
