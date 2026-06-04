## CODE WRITTEN WITH ASSISTANCE FROM CHATGPT
## AUTHORS: ALEX GRIFFITH, JIAXIN YANG, WENYI LU, YUZHU LI, EHRAAZ ATIF

import tkinter as tk
from tkinter import *
from tkinter import messagebox, simpledialog, Toplevel, Label, Button
import random
import string
import json
import os
import pandas as pd
from datetime import date, datetime
from tkcalendar import Calendar
import requests
import json
import re
from sklearn.preprocessing import MinMaxScaler, MultiLabelBinarizer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# -------------------- Load Listings from JSON --------------------
with open('properties.json', 'r') as f:
    listings_data = json.load(f) 

BASE_DIR = os.getcwd()
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)
BOOKING_FILE = os.path.join(DATA_DIR, "bookings.json")
USER_FILE = os.path.join(DATA_DIR, "users.json")

# -------------------- User and Booking Databases --------------------
# Initialize an empty dictionary to hold user information
booking_db = []  # list of dicts with booking info
# -------------------- Load User DB from File --------------------
# If the user data file exists, attempt to load the user data into user_db
user_db = {}
# If the user data file exists, attempt to load the user data into user_db
if os.path.exists(USER_FILE):
    try:
        with open(USER_FILE, "r") as f:
            user_db = json.load(f)   # Load JSON data into dict
    except Exception as e:
        print(f"❌ Failed to load user database: {e}") # Print error message if loading fails

# Save the current user database to a JSON file (default path: USER_FILE)
def save_user_db(file_path=USER_FILE):
    try:
        with open(file_path, "w") as f:
            json.dump(user_db, f, indent=2)
        print(f"👤 User DB saved to {file_path}.")
    except Exception as e:
        print(f"❌ Error saving user DB: {e}")

# -------------------- Helper Functions --------------------
# Generate a unique user ID based on name and random digits, E.g. becca_188
def generate_user_id(name):
    name_part = name.strip().lower().replace(" ", "_")
    number_part = ''.join(random.choices(string.digits, k=3))
    return f"{name_part}_{number_part}"

# Generate a unique booking reference (2 uppercase letters + 8 digits), guaranteed to be unique in booking_db
def generate_booking_reference():
    while True:
        ref = ''.join(random.choices(string.ascii_uppercase, k=2)) + \
              ''.join(random.choices(string.digits, k=8))
        # guaranteed not conflict with existing reference（JSON  booking_number ）
        if not any(b['booking_number'] == ref for b in booking_db):
            return ref

# price scoring - prioritize properties with lower prices
def price_score(prices, budget):
    scaler = MinMaxScaler()

    p = prices.reshape(-1, 1)
    #reshapes vector into 2d column vector so that it's compatible with MinMaxScaler
    p_scaled = scaler.fit_transform(p)
    # returns scaled prices based on the min and max price in the dataset

    cheap_component = 1 - p_scaled
    #inverts the price so that lower prices are rewarded by model

    if budget is None or budget <=0:
        return cheap_component
    # returns cheaper options even if no budget given

    pmax = float(prices.max()) if prices.size else budget
    # uses highest price in the dataset or the budget

    above = np.clip((prices - budget) / max(pmax - budget, 1e-9), 0.0, 1.0)
    # measures how much price > budget, normalized to 0-1 scale
    penalty = 1.0 - above

    return cheap_component[:,0] * penalty

# -------------------- Recommender Functions --------------------
def lower_list_col(s): # ensures uniformity for matching
    return [t.lower() for t in (s or [])]

STOPWORDS = {"a","an","the","place","spot","very","really","and","or","to","for","with","of","in"}
SYNONYMS = {
    # Tags
    "adventure": ["adventure", "outdoors", "exploration", "excursion", "activities"],
    "all-inclusive": ["all-inclusive", "meals included", "package deal", "all meals", "resort package"],
    "beachfront": ["beachfront", "oceanfront", "on the beach", "waterfront", "shoreline"],
    "budget": ["budget", "cheap", "affordable", "low-cost", "economy", "value"],
    "business": ["business", "work trip", "corporate", "conference", "business center"],
    "city center": ["city center", "downtown", "central", "urban core", "main square"],
    "cultural hotspot": ["cultural hotspot", "museum district", "artsy", "heritage", "landmarks"],
    "eco-friendly": ["eco-friendly", "sustainable", "green", "environmentally friendly", "solar powered"],
    "family-friendly": ["family-friendly", "kids welcome", "child-friendly", "safe for children", "play area",
                        "family"],
    "historic": ["historic", "heritage", "old town", "antique", "traditional", "landmark"],
    "luxury": ["luxury", "high-end", "premium", "exclusive", "5-star", "resort", "concierge"],
    "modern": ["modern", "contemporary", "new build", "updated", "stylish", "minimalist"],
    "nature escape": ["nature escape", "forest retreat", "cabin", "mountains", "lakeside", "outdoors"],
    "nightlife": ["nightlife", "bars", "clubs", "pubs", "party"],
    "party spot": ["party spot", "club scene", "lively", "bars", "nightlife"],
    "quiet": ["quiet", "peaceful", "calm", "secluded", "private", "tranquil"],
    "remote": ["remote", "isolated", "off-grid", "far away", "countryside", "secluded"],
    "romantic": ["romantic", "couples", "honeymoon", "cozy", "intimate", "scenic view", "fireplace"],
    "ski-in/ski-out": ["ski-in/ski-out", "ski lodge", "ski resort", "mountain cabin", "on the slopes"],
    "sports access": ["sports access", "stadium nearby", "tennis courts", "golf", "sports complex", "fitness"],
    # features
    "WiFi": ["WiFi", "internet", "wireless", "broadband", "high-speed"],
"air conditioning": ["air conditioning", "AC", "cooling", "climate control", "central air"],
"fireplace": ["fireplace", "hearth", "wood stove", "chimney", "mantel"],
"free parking": ["free parking", "complimentary parking", "garage", "driveway", "carport"],
"gym": ["gym", "fitness center", "workout room", "exercise facility", "fitness studio"],
"hot tub": ["hot tub", "jacuzzi", "spa tub", "whirlpool", "soaking tub"],
"mountain view": ["mountain view", "alpine view", "hill view", "peak view", "scenic mountains"],
"ocean view": ["ocean view", "sea view", "coastal view", "beach view", "waterfront view"],
"pet friendly": ["pet friendly", "pets allowed", "dog friendly", "cat friendly", "animal friendly"],
"pool": ["pool", "swimming pool", "private pool", "lap pool", "infinity pool"]
}

# refines user search query for cosine similarity
def tokenize_prefs(prefs, vocab=None):
    """
    prefs: str or list[str]
    vocab: set[str] of known tags/features (optional, to keep only known terms)
    """
    if isinstance(prefs, str):
        raw = [w.strip().lower() for w in re.split(r"[^a-zA-Z0-9\+\-]+", prefs) if w.strip()]
    else:
        raw = [str(w).lower().strip() for w in (prefs or [])]

    # adds words that are found in SYNONYMS to search
    expanded = []
    for w in raw:
        if w in STOPWORDS:
            continue
        expanded.append(w)
        if w in SYNONYMS:
            expanded.extend(SYNONYMS[w])

    # keep only terms that exist in data (if vocab provided)
    if vocab is not None:
        expanded = [t for t in expanded if t in vocab]

    # remove duplicates
    seen = set()
    out = []
    for t in expanded:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out

# calculate cosine similarity between user search query and property features+tags
def cosine_for_labels(property_words, user_prefs):
# cosine similarity for tags, features
    col_values = property_words.apply(lower_list_col)
    user_list = [t.lower() for t in (user_prefs or [])]

    #build vocab from properties
    vocab = set()
    for lst in col_values:
        for t in lst:
            vocab.add(t)

    user_list = tokenize_prefs(user_prefs, vocab=vocab)
    print(user_list)
    mlb = MultiLabelBinarizer(sparse_output=True)
    X = mlb.fit_transform(col_values) # Property tag vectors
    u = mlb.transform([user_list]) # User preference vector

    if u.sum() == 0:
        return np.zeros(X.shape[0], dtype=float)
    sim = cosine_similarity(X,u).ravel() # flattens array
    return sim

# feed LLM user search query along with property info then ask it to score properties
def llm_ranking(properties, 
                prefs,
                model="google/gemini-flash-1.5-8b",
                api_key="sk-xxxxxxxxxxxxxxxxxx"):  
    
    prompt = f"""
You are given:
- A list of properties (with features & tags).
- A list of user search terms.

Task:
Score each property from 0 to 1 based on how well its features/tags match the search terms. 

Output format (strict JSON, no extra text, no markdown):
[
  {{"score": <float>}},
  {{"score": <float>}},
  ...
]

You must return a JSON array of scores, where:
- The array length is EXACTLY the same as the number of properties provided.
- Each element is an object: "score": float surrounded by curly braces.
- The order of scores MUST match the order of the properties given.
- Do not skip or merge any properties.
- Do not output any text outside of the JSON array.

The number of objects in the array must match the number of properties provided, in the same order.
---

properties: {json.dumps(properties, indent=2)}
search terms: {json.dumps(prefs)}
"""
    
    url = "https://openrouter.ai/api/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        # if supported by OpenRouter, this forces JSON mode
        "response_format": {"type": "json"}
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    response = requests.post(url, headers=headers, json=payload)

    if response.status_code != 200: # check if API call was unsuccessful
        raise RuntimeError(f"HTTP {response.status_code} error: {response.text}")

    result = response.json()

    if "choices" not in result: # check if API returned irregular response
        raise RuntimeError(f"OpenRouter API error: {result}")

    llm_output = result["choices"][0]["message"]["content"].strip()

    # Try parsing JSON safely
    try:
        parsed = json.loads(llm_output)
    except json.JSONDecodeError:
        # Fallback: extract JSON array with regex
        import re
        match = re.search(r"\[.*\]", llm_output, re.DOTALL)
        if not match:
            raise RuntimeError(f"Could not parse JSON from LLM output:\n{llm_output}")
        parsed = json.loads(match.group(0))

    return parsed

# Check if a given date range does not conflict with existing bookings
def is_date_range_available(start, end, booked_dates):
    start = datetime.strptime(start, "%Y-%m-%d")
    end = datetime.strptime(end, "%Y-%m-%d")
    for rng in booked_dates:
        s = datetime.strptime(rng[0], "%Y-%m-%d")
        e = datetime.strptime(rng[1], "%Y-%m-%d")
        if s <= end and start <= e:
            return False
    return True


# Load all booked dates for each listing from the bookings.json file
def load_booked_dates_from_file():
    booked_dict = {}
    if os.path.exists(BOOKING_FILE):
        try:
            with open(BOOKING_FILE, "r") as f:
                data = json.load(f)
                for entry in data:
                    lid = entry["listing_id"]
                    dates = entry["dates"]
                    booked_dict.setdefault(lid, []).append(dates)
        except Exception as e:
            print(f"❌ Failed to load booked dates: {e}")
    return booked_dict

# -------------------- Booking File Setup --------------------
# Save a single booking record to our existing booking file (bookings.json format)
def save_booking_to_file(record, file_path=BOOKING_FILE):
    try:
        # If the file exists, read the current data; otherwise, use an empty list
        if os.path.exists(file_path):
            with open(file_path, "r") as f:
                data = json.load(f)
        else:
            data = []

        data.append(record)        # Append the new booking record to the list

        # Write the updated list back to the file, with indentation
        with open(file_path, "w") as f:
            json.dump(data, f, indent=2)

        print(f"📦 Booking record saved to {file_path}.")
    except Exception as e:
        print(f"❌ Error saving booking record: {e}")   # Catch and display error if saving fails (e.g. permission, disk issue)


# Display two calendar widgets in a popup to select travel start and end dates
# Format：yyyy-mm-dd
def select_dates_with_calendar():
    win = Toplevel() #Create a new popup window
    win.title("Select Travel Dates")

    # Start date calendar (select from today onwards), Disallow past dates
    Label(win, text="Start Date:").grid(row=0, column=0, padx=10, pady=5)
    start_cal = Calendar(win, selectmode='day', mindate=date.today(), showweeknumbers=False, date_pattern='yyyy-mm-dd')
    start_cal.grid(row=1, column=0, padx=10, pady=5)

    # End date calendar, must from start date onward
    Label(win, text="End Date:").grid(row=0, column=1, padx=10, pady=5)
    end_cal = Calendar(win, selectmode='day', mindate=date.today(), showweeknumbers=False, date_pattern='yyyy-mm-dd')
    end_cal.grid(row=1, column=1, padx=10, pady=5)

    result = {}

    # When start date is changed, update min date for end calendar
    def update_end_mindate(event):
        new_start = start_cal.selection_get()
        end_cal.config(mindate=new_start)
        if end_cal.selection_get() < new_start:
            end_cal.selection_set(new_start)

    start_cal.bind("<<CalendarSelected>>", update_end_mindate)


    # Confirm button validates selection and stores dates
    def confirm():
        s = start_cal.selection_get()
        e = end_cal.selection_get()
        if e < s:
            messagebox.showerror("Error", "End date must be after or equal to start date.")
            return
        result['start'] = s.strftime("%Y-%m-%d")
        result['end'] = e.strftime("%Y-%m-%d")
        win.destroy()

    Button(win, text="Confirm", command=confirm).grid(row=2, columnspan=2, pady=10)

    win.grab_set()
    win.wait_window()
    return result.get('start'), result.get('end')

# -------------------- Booking Flow (GUI version) --------------------
def create_booking_based_on_preferences(user_id, user_db):
    user_id = str(user_id)
    # Prompt user for group size (number of people)
    group_size = int(simpledialog.askstring("Booking", "Group size:"))

    # ----- Load tag/feature/location options -----
    all_locations = sorted(set(l.get("location", "Unknown") for l in listings_data))

    # ----- Open Filter Dialog for selecting preferences -----
    def open_filter_dialog():
        dialog = tk.Toplevel(root)
        dialog.title("Choose Location(s)")
        dialog.geometry("700x400")

        selections = {"locations": []}

        def make_listbox(parent, items, label):
            frame = tk.Frame(parent)
            frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            tk.Label(frame, text=label).pack()
            scrollbar = tk.Scrollbar(frame)
            listbox = tk.Listbox(frame, selectmode=tk.MULTIPLE, exportselection=0)
            for item in items:
                listbox.insert(tk.END, item)
            listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
            listbox.config(yscrollcommand=scrollbar.set)
            scrollbar.config(command=listbox.yview)
            return listbox

        loc_listbox = make_listbox(dialog, all_locations, "Locations")

        def confirm():
            selections["locations"] = [loc_listbox.get(i) for i in loc_listbox.curselection()]
            dialog.destroy()

        def cancel():
            selections.clear()
            dialog.destroy()

        tk.Button(dialog, text="Confirm", command=confirm).pack(side=tk.BOTTOM)
        tk.Button(dialog, text="Cancel", command=cancel).pack(side=tk.BOTTOM)

        dialog.grab_set()
        root.wait_window(dialog)
        return selections if selections else None

    # ---- custom scrollable dialog ----
    def scrollable_choice_dialog(title, message, options):
        win = tk.Toplevel(root)
        win.title(title)
        win.geometry("600x400")

        frame = tk.Frame(win)
        frame.pack(fill="both", expand=True, padx=10, pady=10)

        text = tk.Text(frame, wrap="word", height=15)
        text.insert("1.0", message + "\n\n" + "\n".join(options))
        text.config(state="disabled")
        text.pack(side="left", fill="both", expand=True)

        scrollbar = tk.Scrollbar(frame, command=text.yview)
        scrollbar.pack(side="right", fill="y")
        text.config(yscrollcommand=scrollbar.set)

        entry_label = tk.Label(win, text="Enter the number to book:")
        entry_label.pack(pady=(5, 0))
        entry = tk.Entry(win)
        entry.pack(pady=5)

        result = {"value": None}

        def submit():
            try:
                result["value"] = int(entry.get()) - 1
            except ValueError:
                result["value"] = None
            win.destroy()

        tk.Button(win, text="OK", command=submit).pack(pady=(0, 10))

        win.grab_set()
        win.wait_window()
        return result["value"]

    # ---- preferences ----
    user_selections = open_filter_dialog()
    if not user_selections:
        messagebox.showinfo("Cancelled", "No preferences selected.")
        return

    preferred_locations = user_selections["locations"]

    prefs = None
    while not prefs:  # keeps looping if None or ""
        prefs = simpledialog.askstring(
            "Preferences", 
            "Please tell us about your preferences for this booking:"
        )
        if prefs is None:  # user clicked Cancel
            messagebox.showwarning("Required", "Preferences are required to continue.")
        elif not prefs.strip():  # user entered only spaces
            prefs = None
            messagebox.showwarning("Invalid Input", "Please enter a non-empty preference.")


    # ---- budgets ----
    budget_min_input = simpledialog.askstring("Budget", "Minimum budget per night (press Enter to skip):")
    budget_max_input = simpledialog.askstring("Budget", "Maximum budget per night (press Enter to skip):")
    all_prices = [l.get("price_per_night", 0) for l in listings_data if isinstance(l.get("price_per_night", 0), (int, float))]
    bmin = float(budget_min_input) if budget_min_input else 0
    bmax = float(budget_max_input) if budget_max_input else max(all_prices) if all_prices else float("inf")

    if bmax < bmin:
        messagebox.showerror("Input Error", "Maximum budget must be greater than or equal to minimum budget.")
        return

    while True: # loop through all properties to shortlist valid candidates
        travel_start, travel_end = select_dates_with_calendar()
        booked_dates_dict = load_booked_dates_from_file()

        available, prelims, prop_terms = [], [], []
        for listing in listings_data:
            if preferred_locations: # filter for preferred locations
                if listing.get("location", "").lower() not in [loc.lower() for loc in preferred_locations]:
                    continue
            listing_id = listing.get("property_id")
            booked = booked_dates_dict.get(listing_id, [])
            if not is_date_range_available(travel_start, travel_end, booked): # filter for available dates
                continue
            terms = [t.lower() for t in ((listing.get('features', []) or []) + (listing.get('tags', []) or [])) if isinstance(t, str)]
            prop_terms.append(terms)
            prelims.append(listing)

        if (bmin is not None) and (bmax is not None): # filter for properties outside of budget range
            lo, hi = float(min(bmin, bmax)), float(max(bmin, bmax))
            prices = np.array([float(p["price_per_night"]) for p in prelims], dtype=float)
            in_budget = (prices >= lo) & (prices <= hi)
            if in_budget.any():
                keep_idx = np.where(in_budget)[0]
                prelims = [prelims[i] for i in keep_idx]
                prop_terms = [prop_terms[i] for i in keep_idx]
            else:
                print("No properties found in your budget range. ")

        cosine_scores = cosine_for_labels(pd.Series(prop_terms), prefs) # calculate cosing similarity

        # calculate price scores
        price_scores = np.ones(len(cosine_scores)) if (bmax is None or bmin is None) else price_score(np.array([x['price_per_night'] for x in prelims]), (bmax - bmin) / 4 + bmin)
        scores_no_llm = cosine_scores * price_scores # calculate combined scores

        try: # try to get LLM scoring
            output_json = llm_ranking(prop_terms, prefs)
            llm_scores = np.array([x['score'] for x in output_json])
            if llm_scores.shape[0] != len(prelims):
                diff = len(prelims) - llm_scores.shape[0]
                llm_scores = np.concatenate((llm_scores, np.ones(diff))) if diff > 0 else llm_scores[:len(prelims)]
            scores = scores_no_llm * llm_scores
        except Exception as e: # default to cosine and budget combined scores
            print("AI failed, using fallback:", e)
            scores = scores_no_llm

        for i in range(len(prelims)): # attach scores to respective properties
            available.append((scores[i], prelims[i]))

        if not available:
            messagebox.showinfo("No Availability", "❌ No listings available for that date range. Try again.")
        else:
            break

    # sort and display top 5 listings according to score
    available.sort(key=lambda x: x[0], reverse=True)
    top_results = available[:5]
    options = [
    f"{i+1}. {top_results[i][1]['location']} | ${top_results[i][1]['price_per_night']} | {top_results[i][1]['type']}\n"
    f"Features:\n\t- " + "\n\t- ".join(top_results[i][1]['features']) +
    "\n\nTags:\n\t- " + "\n\t- ".join(top_results[i][1]['tags']) + "\n"
    for i in range(len(top_results))
    ]


    # 🔹 use scrollable choice dialog here
    chosen_index = scrollable_choice_dialog("Choose Listing", "Top Matches:", options)
    if chosen_index is None or chosen_index < 0 or chosen_index >= len(top_results):
        messagebox.showinfo("Cancelled", "No listing chosen.")
        return

    chosen_listing = top_results[chosen_index][1]
    chosen_listing.setdefault("booked_dates", []).append([travel_start, travel_end])
    messagebox.showinfo("Booking Confirmed", f"✅ Booking at {chosen_listing['location']} from {travel_start} to {travel_end}")

    booking_record = { # construct booking
        "booking_number": generate_booking_reference(),
        "user_id": user_id,
        "listing_id": chosen_listing["property_id"],
        "dates": [travel_start, travel_end]
    }
    save_booking_to_file(booking_record)


# -------------------- UI --------------------
def clear_window(): # Remove all widgets from the root window
    for widget in root.winfo_children():
        widget.destroy()

def switch_to_login(): # Switch to login screen
    clear_window()
    tk.Label(root, text="Login", font=("Arial", 14, "bold")).pack(pady=20)
    tk.Label(root, text="User ID:").pack(pady=(10, 0))
    global login_user_id_entry
    login_user_id_entry = tk.Entry(root, width=30)
    login_user_id_entry.pack(pady=(0, 10))

    tk.Label(root, text="Password:").pack(pady=(10, 0))
    global login_password_entry
    login_password_entry = tk.Entry(root, show="*", width=30)
    login_password_entry.pack(pady=(0, 20))

    tk.Button(root, text="Login", command=login, width=20).pack(pady=10)
    tk.Button(root, text="Create New Account", command=switch_to_create, width=20).pack(pady=5)


def switch_to_create(): # Switch to create account screen"
    clear_window()
    tk.Label(root, text="Create Account", font=("Arial", 18, "bold")).pack(pady=20)

    tk.Label(root, text="Name:").pack(pady=(10, 0))
    global name_entry
    name_entry = tk.Entry(root, width=30)
    name_entry.pack(pady=(0, 10))

    tk.Label(root, text="Password:").pack(pady=(10, 0))
    global password_entry
    password_entry = tk.Entry(root, show="*", width=30)
    password_entry.pack(pady=(0, 20))

    tk.Button(root, text="Create Account", command=create_account, width=20).pack(pady=10)
    tk.Button(root, text="Back to Login", command=switch_to_login, width=20).pack(pady=5)



def login(): # Validate login credentials
    uid = login_user_id_entry.get()
    pw = login_password_entry.get()
    if uid in user_db and user_db[uid]['password'] == pw:
        show_main_menu(uid, user_db)
    else:
        messagebox.showerror("Login Failed", "Invalid User ID or Password")

def create_account(): # Create a new user account
    name = name_entry.get()
    password = password_entry.get()

    if not name or not password:
        messagebox.showwarning("Missing Info", "Please fill out all fields.")
        return

    uid = generate_user_id(name) # Generate Unique User ID
    user_db[uid] = {'name': name, 'password': password}
    save_user_db()
    messagebox.showinfo("Account Created", f"Your user ID is: {uid}")
    switch_to_login()

# User profile management
def manage_profile(user_id):
    clear_window()
    user = user_db[user_id]
    tk.Label(root, text="Manage Profile", font=("Arial", 14, "bold")).pack(pady=10)

    tk.Label(root, text=f"User ID: {user_id}").pack()

    # Let user input their Name
    tk.Label(root, text="Name:").pack()
    name_var = tk.StringVar(value=user['name'])
    name_entry = tk.Entry(root, textvariable=name_var)
    name_entry.pack()

    # Let user create their own password
    tk.Label(root, text="Password:").pack()
    pw_var = tk.StringVar(value=user['password'])
    pw_entry = tk.Entry(root, textvariable=pw_var, show="*")
    pw_entry.pack()

    # Save Profile Changes
    def save_changes():
        user['name'] = name_var.get()
        user['password'] = pw_var.get()
        save_user_db()
        messagebox.showinfo("Success", "✅ Profile updated successfully!")
        show_main_menu(user_id, user_db)

    #  Delete account and associated bookings
    def delete_account():
        confirm = messagebox.askyesno("Confirm Deletion",
                                      "⚠️ Are you sure you want to delete your account? This cannot be undone.")
        if confirm:
            # 1. Delete User
            del user_db[user_id]
            save_user_db()
            # 2. Remover the user's booking from booking_db
            global booking_db
            booking_db = [b for b in booking_db if b['user_id'] != user_id]

            # 3. Update bookings.json
            try:
                if os.path.exists(BOOKING_FILE):
                    with open(BOOKING_FILE, "r") as f:
                        file_bookings = json.load(f)
                    file_bookings = [b for b in file_bookings if b['user_id'] != user_id]
                    with open(BOOKING_FILE, "w") as f:
                        json.dump(file_bookings, f, indent=2)
            except Exception as e:
                print(f"❌ Error updating booking file after account deletion: {e}")

            messagebox.showinfo("Deleted", "✅ Your account has been deleted.")
            switch_to_login()

    tk.Button(root, text="Save Changes", command=save_changes).pack(pady=5)
    tk.Button(root, text="Back to Menu", command=lambda: show_main_menu(user_id, user_db)).pack(pady=5)
    tk.Button(root, text="❌ Delete My Account", command=delete_account, fg="red").pack(pady=10)

# Show all bookings of current user
def show_user_bookings(user_id):
    clear_window()
    tk.Label(root, text="My Bookings", font=("Arial", 14, "bold")).pack(pady=10)

    # Loading booking Data
    bookings = []
    if os.path.exists(BOOKING_FILE):
        try:
            with open(BOOKING_FILE, "r") as f:
                all_bookings = json.load(f)
                bookings = [b for b in all_bookings if b['user_id'] == user_id]
        except Exception as e:
            messagebox.showerror("Error", f"❌ Failed to load bookings: {e}")
            return
    else:
        messagebox.showinfo("No Bookings", "No booking file found.")
        return

    if not bookings:
        tk.Label(root, text="You have no bookings yet.").pack(pady=10)
    else:
        for b in bookings:
            listing = next((l for l in listings_data if l["property_id"] == b["listing_id"]), None)
            if listing:
                location = listing.get("location", "Unknown Location")
                date_range = f"{b['dates'][0]} to {b['dates'][1]}"
                tk.Label(root, text=f"📍 {location} | 🏠 ID: {b['listing_id']} | 📅 {date_range} | Ref: {b['booking_number']}").pack(pady=3)
            else:
                tk.Label(root, text=f"🏠 Unknown Listing | ID: {b['listing_id']} | 📅 {b['dates'][0]} to {b['dates'][1]}").pack(pady=3)

    tk.Button(root, text="Back to Menu", command=lambda: show_main_menu(user_id, user_db)).pack(pady=10)

# Cancel booking for a user
def cancel_user_booking(user_id):
    clear_window()
    tk.Label(root, text="Cancel Booking", font=("Arial", 14, "bold")).pack(pady=10)

    if not os.path.exists(BOOKING_FILE):
        tk.Label(root, text="No bookings found.").pack(pady=10)
        tk.Button(root, text="Back to Menu", command=lambda: show_main_menu(user_id, user_db)).pack()
        return

    with open(BOOKING_FILE, "r") as f:
        all_bookings = json.load(f)

    user_bookings = [b for b in all_bookings if b['user_id'] == user_id]

    if not user_bookings:
        tk.Label(root, text="You have no bookings to cancel.").pack(pady=10)
        tk.Button(root, text="Back to Menu", command=lambda: show_main_menu(user_id, user_db)).pack()
        return

    # Show all bookings with index
    for idx, b in enumerate(user_bookings):
        listing = next((l for l in listings_data if l["property_id"] == b["listing_id"]), None)
        location = listing["location"] if listing else "Unknown"
        label = f"{idx + 1}. {location} | 🏠 ID: {b['listing_id']} | 📅 {b['dates'][0]} to {b['dates'][1]} | Ref: {b['booking_number']}"
        tk.Label(root, text=label).pack()

    #  Ask user to enter booking number to cancel
    def perform_cancel():
        cancelled = False
        try:
            choice = int(entry.get()) - 1
            if 0 <= choice < len(user_bookings):
                booking_to_cancel = user_bookings[choice]
                # remove from all_bookings
                all_bookings.remove(booking_to_cancel)

                # booked_dates
                for listing in listings_data:
                    if listing["property_id"] == booking_to_cancel["listing_id"]:
                        if "booked_dates" in listing:
                            listing["booked_dates"] = [
                                d for d in listing["booked_dates"]
                                if d != booking_to_cancel["dates"]
                            ]

                # write to file
                with open(BOOKING_FILE, "w") as f:
                    json.dump(all_bookings, f, indent=2)

                messagebox.showinfo("Cancelled", "✅ Booking has been cancelled.")
                cancelled = True
                show_main_menu(user_id)
            else:
                messagebox.showwarning("Invalid Choice", "Please enter a valid number.")
        except:
            if not cancelled: 
                messagebox.showerror("Error", "Please enter a number.")

    tk.Label(root, text="Enter the number of the booking to cancel:").pack(pady=5)
    entry = tk.Entry(root)
    entry.pack()
    tk.Button(root, text="Cancel Booking", command=perform_cancel).pack(pady=5)
    tk.Button(root, text="Back to Menu", command=lambda: show_main_menu(user_id, user_db)).pack(pady=5)

# Main menu interface
def show_main_menu(user_id, users_db):
    clear_window()
    tk.Label(root, text="High 5ive Airbnb", font=("Arial", 20, "bold")).pack(pady=10)
    tk.Label(root, text=f"Welcome, {user_db[user_id]['name']} (User ID: {user_id})").pack(pady=5)
    tk.Button(root, text="Manage My Profile", command=lambda: manage_profile(user_id)).pack(pady=5)
    tk.Button(root, text="Book a new property", command=lambda: create_booking_based_on_preferences(user_id, users_db)).pack(pady=5)
    tk.Button(root, text="View my bookings", command=lambda: show_user_bookings(user_id)).pack(pady=5)
    tk.Button(root, text="Back to Login", command=switch_to_login).pack(pady=10)
    tk.Button(root, text="Cancel my bookings", command=lambda: cancel_user_booking(user_id)).pack(pady=5)

# -------------------- App Entry --------------------
root = tk.Tk()
default_font = ("Arial", 16)
root.option_add("*Font", default_font)
root.title("User Account Management")
root.geometry("600x600")
switch_to_login()
root.mainloop()
