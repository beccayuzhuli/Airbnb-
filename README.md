# High 5ive Canadian Summer Home Booking Program Usage Guide

### This project provides a Tkinter-based GUI to manage user profiles and book listings, and to recommend properties from a cleaned dataset. The goal is to simulate a rental platform where recommendations are ranked using data-driven scoring (price fit + cosine similarity), while optionally integrating with an LLM to provide natural-language explanations, travel highlights, or synthetic property listings.
---

## What’s Included

- **`app_team_3.py`** — main Tkinter application
- **User & Booking Storage**
  - `users.json` — persists accounts & profiles
  - `bookings.json` — saves confirmed bookings
- **Listings Dataset**
  - `properties.json` — properties with tags/features/prices/availability (provided separately)

---

## 1. Key Features

- **Profile Management**
  - Create, edit, and manage user accounts with persistent storage in `users.json` 
- **Recommendation System**
  - Price fit scoring (budget range alignment).
  - **Cosine similarity** over tags/features (scikit-learn).
  - Composite ranking → Top-N results.
- **Booking Flow**
  - Calendar date picker with blackout of unavailable dates
  - Booking confirmation with a unique reference ID
  - Persists to `bookings.json`


### Architecture Diagram
```text
[ User (Login/Create) ]
            |
            v
   [ User Profile Form ]  --->  persists  --->  users.json
            |
            v
  [ Recommendation Engine ]
   |  - price fit score
   |  - cosine similarity (tags/features)
   |  - composite ranking
            |
            v
     [ Top-N Listings UI ]  --->  (optional) LLM explanation / re-ranking
            |
            v
     [ Booking Workflow ]  --->  bookings.json
            ^
            |
  [ Availability / Calendar (tkcalendar) ]
```
## 2. Set up instruction
### 2.1 Requirement
- Python **3.9+**
- System Tk support (Tkinter ships with most Python distributions)
- Packages:
  - `pandas`, `numpy`, `scikit-learn`, `requests`, `tkcalendar`

Install them:
```bash
pip install pandas numpy scikit-learn requests tkcalendar
```

> If you use a virtual environment:
> ```bash
> python -m venv .venv
> source .venv/bin/activate   # Windows: .venv\Scripts\activate
> pip install -r requirements.txt
> ```

---

### 2.2 How to Run

From the project folder:

```bash
# macOS/Linux
python "app_team_3.py"

# Windows (PowerShell/CMD)
python "app_team_3.py"

```

The GUI launches directly (the script initializes `Tk()` and calls `mainloop()` at import/run time).

### 2.3 First-Time Setup Steps
1. Make sure `properties.json` is in the same folder as the script.
2. Install dependencies (see above).
3. Run the script. The app will create `users.json` and `bookings.json` on first use.

---

## 3. Usage Guide
### 3.1 How to create User Profiles
To create a user profile, follow the steps below:

1. **Launch the Application**
   - Run the Python script to start the GUI main window.

2. **Access the Create Profile Page**
   - On the login screen, click the **"Create New Account"** button located below the login fields.

3. **Fill Out Profile Information**
   - In the "Create Account" window, enter the following:
     - **Name**: Your full name or preferred display name.
     - **Password**: A secure password of your choice.

4. **Receive Your User ID**
   - After clicking **"Create Account"**, the system will generate a unique **User ID** (e.g., `user_218`).
   - A confirmation message will display your User ID.
   - Please save your User ID for your future logins!
   - After saving the User ID, the program will lead you back to the login page.

---
### 3.2 How to View, Edit, or Delete Profiles

1. **Login to Your Account**
   - Use your given **User ID** and **Password** on the login screen.

2. **Access Profile Settings**
   - After logging in, click **"Manage My Profile"** from the main menu.

3. **Edit Profile Information**
   - You can update the following fields:
     - **Name**
     - **Password**
   - Click **"Save Changes"** to store your updates.

4. **Delete Your Account**
   - At the bottom of the profile page, there is an option to **"❌ Delete My Account"**.
   - This action is permanent and will:
     - Delete your user data.
     - Remove all your bookings.
     - Update the bookings file accordingly.

---
### 3.3 How to Book a Property

1. **Select "Book a New Property"** from the main menu.

2. **Enter Basic Preferences**
   - Enter your Group size (number of guests).
   - Select Preferred **locations** from a checklist. (you can select multiple cities!)
   - Enter your **personal preferences** (e.g., "ocean view, hiking, wifi").
      - The entered personal preferences will be automatically updated to the user profile. 

3. **Optional: Set Budget**
   - You may input a **minimum** and **maximum** budget per night.
   - If skipped, the system assumes a wide price range.

4. **Select Travel Dates**
   - A calendar popup allows you to choose: **Start date** and **End date** for your trip.
   - Past dates are disabled, and the end date must be after the start.

5. **AI-Powered  + Internal Math Scoring System**
   - The system uses:
   - **Cosine similarity** between listing tags, features and your preferences as well as a list of similar words to help the program know what to look for when searching.
   - **Price optimization** based on your budget. The code rewards cheaper prices if they are meeting the features asked for.
 
6. **Top 5 Recommendations**
   - The system will carefully match your preferences and recommend the top 5 properties that best fit your needs. This may take a moment, so we kindly ask for your patience while it processes.
   - Listings are sorted by their match score.
   - The recommendation will present a summarized list of properties, highlighting their key features, associated tags, and overall match score.

7. **Choose a Property**
   - From the top 5 recommended listings, select a property by its number.

8. **Confirmation and Booking**
   - The booking will be recorded, and a **unique reference number** (e.g., `GH34567812`) will be assigned.
   - A popup confirms the booking with location and dates.

---
### 3.4 How to view or delete the bookings
1. **View Bookings**
   - Use **"View My Bookings"** from the main menu to see all past and upcoming bookings.
   - Each booking includes:
     - Listing ID
     - Location
     - Dates
     - Booking Reference

2. **Cancel a Booking**
   - Use **"Cancel My Bookings"** from the main menu to see a numbered list of your active bookings.
   - Select the number corresponding to the booking you'd like to cancel.
   - The booking will be removed, and the dates will be made available again.

---
## 4. Data & Storage

- In this program, we store the user data and the updated preferences inside user.json.
- The booking records are also stored in booking.json.
- The properties.json are the property listings we generated using LLM for the properties that can be booked.

---
### 4.1 Format Explanation

#### `users.json`
- Example:
```json
{
  "user_218": {
    "name": "User",
    "environment": "Nature, quiet, hiking",
    "password": "123"
  }
}
```

#### `bookings.json`
- Example:
```json
[
  {
    "booking_number": "GH34567812",
    "user_id": "user_218",
    "listing_id": "P102",
    "dates": ["2025-09-01", "2025-09-05"]
  }
]
```

#### `properties.json`
- Example:
```json
[
 {
    "property_id": 45236,
    "location": "Calgary",
    "type": "loft",
    "price_per_night": 276.58,
    "features": [
      "fireplace",
      "hot tub",
      "ocean view"
    ]
]
```
---
### 4.2 Persistence Model

- **users.json** is updated when:
  - A new account is created.
  - Profile information is edited.
  - A user account is deleted.

- **bookings.json** is updated when:
  - A booking is made (a new record is appended).
  - A booking is cancelled (the record is removed).
  - A user account is deleted (removes all bookings under that user).

- **properties.json** is a static dataset and is not modified during runtime. It provides the listing database for recommendations.

- All updates are saved immediately using Python's `json.dump()` method, ensuring data persists even after the app is closed.

### Notes

- All JSON files are stored in a `data/` directory, which is automatically created if it doesn't exist.

### Reference
- OpenAI. (2025). ChatGPT [Large language model]. https://chat.openai.com/
