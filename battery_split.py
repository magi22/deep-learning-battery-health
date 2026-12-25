def split_batteries(df):
    all_batteries = sorted(df["battery_id"].unique())
    if len(all_batteries) < 9:
        raise ValueError("Il faut au moins 9 batteries pour ce split.")
    test_batteries  = all_batteries[-4:]
    val_batteries   = all_batteries[-8:-4]
    train_batteries = all_batteries[:-8]
    return train_batteries, val_batteries, test_batteries
