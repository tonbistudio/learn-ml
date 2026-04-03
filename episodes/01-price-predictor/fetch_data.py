"""
Fetch Pokemon card data from the Pokemon TCG API.
Returns card attributes + TCGPlayer market prices.
"""

import requests
import pandas as pd
import time
import json

API_BASE = "https://api.pokemontcg.io/v2/cards"

# We'll pull from several popular modern sets that have good price data
SETS = [
    "sv1",    # Scarlet & Violet base
    "sv2",    # Paldea Evolved
    "sv3",    # Obsidian Flames
    "sv3pt5",  # 151
    "sv4",    # Paradox Rift
    "sv5",    # Temporal Forces
    "sv6",    # Twilight Masquerade
    "sv7",    # Stellar Crown
    "sv8",    # Surging Sparks
    "swsh12",  # Silver Tempest
    "swsh11",  # Lost Origin
    "swsh9",   # Brilliant Stars
    "swsh7",   # Evolving Skies
]


def fetch_cards_from_set(set_id: str, page: int = 1, page_size: int = 250) -> dict:
    """Fetch a page of cards from a specific set."""
    params = {
        "q": f"set.id:{set_id}",
        "page": page,
        "pageSize": page_size,
        "orderBy": "number",
    }
    resp = requests.get(API_BASE, params=params)
    resp.raise_for_status()
    return resp.json()


def extract_card_features(card: dict) -> dict | None:
    """Pull the features we care about from a card API response."""
    # Skip cards without TCGPlayer price data
    tcg = card.get("tcgplayer", {})
    prices = tcg.get("prices", {})

    # Try to get a market price (prefer normal, then holofoil, then reverseHolofoil)
    market_price = None
    price_variant = None
    for variant in ["normal", "holofoil", "reverseHolofoil", "1stEditionHolofoil", "unlimitedHolofoil"]:
        if variant in prices and prices[variant].get("market"):
            market_price = prices[variant]["market"]
            price_variant = variant
            break

    # Skip if no market price
    if market_price is None:
        return None

    # Extract types (could be multiple)
    types = card.get("types", [])
    primary_type = types[0] if types else "None"

    # Extract subtypes
    subtypes = card.get("subtypes", [])
    is_ex = "ex" in subtypes or "EX" in subtypes
    is_v = "V" in subtypes
    is_vmax = "VMAX" in subtypes
    is_vstar = "VSTAR" in subtypes
    is_gx = "GX" in subtypes

    # Rarity
    rarity = card.get("rarity", "Unknown")

    # Set info
    set_info = card.get("set", {})

    return {
        "name": card.get("name", ""),
        "set_name": set_info.get("name", ""),
        "set_id": set_info.get("id", ""),
        "set_number": card.get("number", ""),
        "set_total": set_info.get("printedTotal", 0),
        "supertype": card.get("supertype", ""),  # Pokemon, Trainer, Energy
        "primary_type": primary_type,
        "rarity": rarity,
        "hp": int(card.get("hp", 0)) if card.get("hp", "").isdigit() else 0,
        "is_ex": is_ex,
        "is_v": is_v,
        "is_vmax": is_vmax,
        "is_vstar": is_vstar,
        "is_gx": is_gx,
        "is_holographic": price_variant in ["holofoil", "reverseHolofoil", "1stEditionHolofoil", "unlimitedHolofoil"],
        "num_attacks": len(card.get("attacks", [])),
        "has_ability": len(card.get("abilities", [])) > 0,
        "retreat_cost": len(card.get("retreatCost", [])),
        "num_weaknesses": len(card.get("weaknesses", [])),
        "num_resistances": len(card.get("resistances", [])),
        "set_release_year": int(set_info.get("releaseDate", "2024")[:4]),
        "is_secret_rare": int(card.get("number", "0").replace("TG", "").replace("GG", "").split("/")[0] if "/" not in str(card.get("number", "")) else card.get("number", "0").split("/")[0]) > set_info.get("printedTotal", 999) if card.get("number", "0").split("/")[0].isdigit() else False,
        "price_variant": price_variant,
        "market_price": market_price,
        "image_url": card.get("images", {}).get("small", ""),
    }


def main():
    all_cards = []

    for set_id in SETS:
        print(f"Fetching {set_id}...", end=" ")
        try:
            data = fetch_cards_from_set(set_id)
            cards = data.get("data", [])
            count = 0

            for card in cards:
                features = extract_card_features(card)
                if features:
                    all_cards.append(features)
                    count += 1

            # Check if there are more pages
            total = data.get("totalCount", 0)
            fetched = len(cards)
            page = 2
            while fetched < total:
                time.sleep(0.5)  # Be nice to the API
                data = fetch_cards_from_set(set_id, page=page)
                cards = data.get("data", [])
                for card in cards:
                    features = extract_card_features(card)
                    if features:
                        all_cards.append(features)
                        count += 1
                fetched += len(cards)
                page += 1

            print(f"{count} cards with prices")

        except Exception as e:
            print(f"Error: {e}")

        time.sleep(1)  # Rate limit between sets

    # Create DataFrame
    df = pd.DataFrame(all_cards)

    # Filter out very cheap cards (< $0.10) as they add noise
    df = df[df["market_price"] >= 0.10]

    # Save first
    out_path = "pokemon_cards.csv"
    df.to_csv(out_path, index=False, encoding="utf-8")
    with open("pokemon_cards_raw.json", "w", encoding="utf-8") as f:
        json.dump(all_cards, f, indent=2)

    # Print summary (ascii-safe)
    print(f"\nTotal cards with price data: {len(df)}")
    print(f"Price range: ${df['market_price'].min():.2f} - ${df['market_price'].max():.2f}")
    print(f"Median price: ${df['market_price'].median():.2f}")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
