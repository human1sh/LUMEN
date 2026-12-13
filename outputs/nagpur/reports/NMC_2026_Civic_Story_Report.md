---
title: "The Lights of Nagpur (2018–2026)"
subtitle: "A Plain-Language Satellite Audit for Nagpur's 5-Year Solar Streetlight Transition (NMC SNO. 53)"
author: "LUMEN Earth Observation Team (ISRO ResourceSat-2A + NASA Black Marble)"
date: "November 2026"
geometry: "margin=0.78in"
fontsize: 10pt
colorlinks: true
linkcolor: NavyBlue
---

# 1. The Challenge: Nagpur’s Solar Streetlight Goal and Its Hidden Dark Pockets

In its 2026 civic budget, the **Nagpur Municipal Corporation (NMC)** set a bold five-year target under **Budget Item SNO. 53 (Electrical Department)**: **convert every streetlight in Nagpur to solar energy**.

Behind this goal sits an eight-year history of streetlighting challenges. In **May 2018**, NMC had to cancel its first major LED streetlight contract after a private contractor replaced only **565 out of 26,712** assigned lamps. When zonal agencies took over between **2019 and 2021**, they successfully cut municipal electricity bills by automatically dimming streetlights by **40% after 10:00 PM** and **50% past midnight**—but citizens across older neighborhoods and flyovers repeatedly reported dark lanes, slow repairs, and poorly lit intersections.

That left city engineers with one urgent, practical question:
> **We cannot replace every streetlight in Nagpur on Day 1. Where are the darkest built-up neighborhoods right now, which zones have been neglected the longest, and how can we verify real progress from space?**

---

# 2. Why Satellites—and Why Our Made-in-India Approach Was Chosen

Sending ground teams with light meters down every street in a 220+ km² city takes months and quickly goes out of date. On the other hand, free global night-light maps from space are blurry—each pixel is nearly **half a kilometer wide**, blending bright highways, dark residential alleys, parks, and water bodies into one smudge.

We solved this using **LUMEN**, an indigenous Indian AI system powered by **ISRO’s ResourceSat-2A satellite**, built around two strict ground rules:

- **Two ISRO Eyes, Each Used for What It Does Best:**
  - **ISRO LISS-3 (24-meter detail, 4 bands)** acts as the **science engine**. It sharpens blurry NASA night-light maps down to 24-meter blocks while obeying a strict rule of physics: *never invent or lose light* (preserving total brightness to within `0.22%–0.31%`), and automatically stripping away false skyglow over parks and water bodies so only real built-up areas are audited.
  - **ISRO LISS-4 (5-meter detail)** acts as the **street-level navigation map**—**17 times sharper**—so once a dark neighborhood is found, engineers can zoom straight into the exact lanes, houses, and junctions that need solar poles.
- **Zero Cheating (Tested Blind on Nagpur):** To prove our system truly understands Indian cities rather than memorizing Nagpur, we trained it on **four completely different cities—Delhi, Pune, Bengaluru, and Hyderabad**—and ran it on Nagpur **without ever showing it Nagpur during training**. That four-city training boosted our accuracy at separating urban built-up areas from green/water surfaces from **71.9% to 84.6%**.

![Nagpur Seen by ISRO LISS-4 at 5-Meter Natural-Color Detail](../figures/nagpur_isro_only_truecolor_5m.png)

---

# 3. What Eight Years of Nagpur Nights Revealed (2018 → 2025)

To avoid any guesswork, we used **one single, consistent night-light archive** (*NASA Black Marble Collection 002*) for every single year from **2018 through 2025**, plus **November 2026** as our live starting point. Here is how Nagpur’s nightscape changed year by year:

| Period | What Happened on the Ground | What the Satellite Measured |
|---|---|---|
| **2018** | Old sodium lamps still dominant; NMC cancels stalled LED contract (May 2018). | Built-up brightness starts at **333.5** units. |
| **2019–2020** | Zonal LED rollout begins with **40–50% midnight dimming**; COVID-19 lockdown hits in 2020. | Brightness drops **23.1%** to its lowest point (**256.4**) in 2020. |
| **2021–2022** | City reopens; new outer roads and peri-urban layouts expand rapidly. | Brightness climbs back to **301.6**, especially along outer corridors. |
| **2023–2025** | Rapid urban growth across south, west, and outer Nagpur; high-mast lights added on key highways. | Brightness surges past 2018 to **416.5** (**+24.9%** above 2018). |

![Eight Years of Nagpur Nightscape Change (2018–2025)](../figures/nagpur_timeline_2018_2025.png)

### The Hidden Inequality: Three Historic Zones Were Left Behind
Even though **55.7%** of Nagpur’s built-up area grew brighter between 2018 and 2025 (led by **Dharampeth** and **Laxmi Nagar**), **three historic inner zones actually got darker over the entire eight-year period**.

To rank streetlight neglect fairly across Nagpur’s 10 administrative zones, we built a simple **0 to 100 Streetlight Deficit Score (SPMDI)**—combining how much of a zone stays dark year after year, how much is getting darker, how uneven the lighting is between main roads and side lanes, and how far below the city average it sits:

| Priority | NMC Zone | Deficit Score (0–100) | Plain-English Diagnosis |
|---:|---|---:|---|
| **1** | **Mangalwari (Zone 10)** | **71.8 (Critical)** | Nearly half (**46.5%**) stays chronically dark; average lighting fell every year since 2018. |
| **2** | **Gandhibagh (Zone 6)** | **65.6 (Critical)** | Dense heritage lanes; **highest gap** between bright main roads and dark inner alleys; holds **11 of Nagpur’s Top-20 dark spots**. |
| **3** | **Hanuman Nagar (Zone 3)** | **58.2 (High)** | Over a third (**38.3%**) chronically under-lit and still declining. |
| **4** | **Dhantoli (Zone 4)** | **53.9 (High)** | Bright around main squares, but deep dark pockets remain in side streets. |
| **9–10** | **Laxmi Nagar (26.0) & Dharampeth (23.8)** | **Low Deficit** | Best-maintained lighting in Nagpur; **65%–70%** of built-up area brightened since 2018. |

![Which NMC Zones Have the Highest Streetlight Deficit (0–100)](../figures/nagpur_spmdi_ward_negligence.png)

---

# 4. Priority Dark-Spots, Road Safety & Street-Level Zooms

## 4.1 Top-20 Phase-1 Solar Streetlight Dark-Spots
After masking out parks, trees, and water bodies, we isolated the darkest 25% of built-up neighborhoods and ranked the **Top-20 contiguous priority clusters** (`10.30 hectares` in 2025, exported with exact GPS coordinates and boundaries for QGIS). Over half sit in **Zone 6 (Gandhibagh)** and neighboring central-eastern pockets.

![Citywide 24-Meter Night-Lights & Top-20 Solar Streetlight Dark-Spots](../figures/nagpur_darkspots_overview.png)

## 4.2 Accident Blackspots: Where Lighting Worked—and Where Urgent Action Is Needed
Nagpur Traffic Police monitor **23 official accident blackspots** (500-meter highway and junction stretches with recurring fatal crashes). Encouragingly, Nagpur’s citywide road deaths dropped sharply from **345 in 2024 to 270 in 2025** following high-mast lighting and safety drives.

When we checked **10 official blackspots** from space between 2018 and 2025:
- **5 Blackspots Brightened Dramatically** (matching high-mast lighting upgrades): **MIDC Hingna / IC Square (+181.5%)**, **Wadi / 8th Mile (+116.8%)**, **Khapri Naka (+50.6%)**, **Kalamna Market (+34.9%)**, and **Bhandewadi / Pardi (+12.7%)**.
- **4 Blackspots Are STILL Getting Darker** and urgently need Phase-1 solar high-mast lights:
  1. **Mankapur Square** — **50% of surrounding built-up area is under-lit**, down **-14.7%**.
  2. **Hingna T-Point** — down **-31.4%**, with **25%** dark built-up surroundings.
  3. **Indora Chowk** — down **-24.4%** since 2018.
  4. **Dighori Naka** — down **-16.5%** since 2018.

![Streetlight Trends at Nagpur's Official Accident Blackspots](../figures/nagpur_accident_lighting_correlation.png)

## 4.3 Zooming Down to Street Level (5-Meter ISRO LISS-4)
Overlaying our 24-meter dark-spot maps onto **5-meter ISRO LISS-4 imagery** lets NMC electrical engineers see the exact residential blocks and crossroads inside **Gandhibagh, Mangalwari, Mankapur Square, and Hingna T-Point** before sending out field crews:

![5-Meter Street-Level Engineering Zooms on Nagpur's Top Priority Sites](../figures/nagpur_liss4_5_8m_priority_zooms.png)

---

# 5. Three Actions NMC Can Implement Tomorrow Morning

1. **Launch Phase-1 Solar Streetlights Where Neglect Is Highest (SNO. 53):** Open our ready-to-use QGIS map (`nagpur_darkspot_priorities.gpkg`) and send Electrical Department ground survey teams straight to the **Top-20 priority dark clusters**—starting in **Gandhibagh, Mangalwari, and Hanuman Nagar**—instead of surveying the whole city blindly.
2. **Install Solar High-Mast Lights at the 4 Darkening Blackspots:** Coordinate with Nagpur Traffic Police to prioritize **Mankapur Square, Hingna T-Point, Indora Chowk, and Dighori Naka** immediately.
3. **Turn On Monthly Satellite Verification (Starting Now):** Once Phase-1 solar poles go up, run our automated **monthly NASA Black Marble check** (anchored to **November 2026** as "Month 0") to verify from space that newly funded neighborhoods genuinely brighten before releasing contractor payments.

---

### Honest Limits (What Satellites Can and Cannot Do)
- **Neighborhoods, Not Individual Bulbs:** A 24-meter satellite map pinpoints *under-lit streets, lanes, and junctions*, not a single broken lamp post. It should **guide and speed up—never replace—ground electrical inspections**.
- **Late-Night Snapshot (~1:30 AM):** The night-light satellite passes over Nagpur around **1:30 AM**, so darker readings reflect a mix of missing/broken lights, NMC’s scheduled 50% post-midnight dimming, and the fact that satellite sensors are slightly less sensitive to cool-white LEDs than old yellow sodium lamps.
- **Zone Proxy Boundaries:** Our 10-zone scores use spatial approximations around NMC’s 10 zone headquarters; dropping in NMC’s official 38-Prabhag ward boundary map upgrades the exact same pipeline to ward-level precision in minutes.
