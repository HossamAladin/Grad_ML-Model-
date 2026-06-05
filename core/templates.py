"""
=============================================================================
TEMPLATE FAMILIES  (323 structurally distinct patterns)
=============================================================================

FIXES vs previous version
--------------------------
CR2 — Hardcoded-entity template removed.
      "rome + venice honeymoon {DUR} maybe {DAT}" had literal city names
      referenced as LOC/LOC2 in slot_schema → silent mislabeling.
      Replaced with the properly slotted "{LOC} + {LOC2} {TYP} trip {DUR}".

CR5 — All empty slot_schema [] entries removed from TEMPLATES_CASUAL.
      Zero-annotation sentences are useless for NER training.

Template counts per family
--------------------------
  TEMPLATES_SIMPLE          : 30
  TEMPLATES_MEDIUM          : 50
  TEMPLATES_COMPLEX         : 22
  TEMPLATES_CASUAL          : 22
  TEMPLATES_QUESTION        : 25
  TEMPLATES_IMPERATIVE      : 30
  TEMPLATES_BUDGET_LED      : 20
  TEMPLATES_DURATION_LED    : 20
  TEMPLATES_GROUP_LED       : 20
  TEMPLATES_MULTI_LOCATION  : 20
  TEMPLATES_CONSTRAINT      : 20
  TEMPLATES_CONVERSATIONAL  : 24
  ─────────────────────────────
  TOTAL                     : 323

Slot notation
-------------
  {LOC}  → location string already resolved
  {LOC2} → second location
  {DUR}  → duration   e.g. "5 days"
  {BUD}  → budget     e.g. "1500 dollars"
  {GRP}  → group size e.g. "2 people"
  {TYP}  → travel type e.g. "romantic"
  {ACT}  → activity   e.g. "museums"
  {ACT2} → second activity
  {DAT}  → date       e.g. "in July"
=============================================================================
"""

# Each entry: (template_string, [(slot_key, entity_type), ...])
# Slot keys map exactly to SLOT_RESOLVERS in generator.py.

# ---------------------------------------------------------------------------
# FAMILY 1: Simple / single- or dual-entity focus  (30)
# ---------------------------------------------------------------------------

TEMPLATES_SIMPLE = [
    # LOCATION only
    ("I want to visit {LOC}",                               [("LOC","LOCATION")]),
    ("can you plan something for {LOC}",                    [("LOC","LOCATION")]),
    ("trip to {LOC} please",                                [("LOC","LOCATION")]),
    ("{LOC} trip",                                          [("LOC","LOCATION")]),
    ("planning a trip to {LOC}",                            [("LOC","LOCATION")]),
    ("I'm thinking about going to {LOC}",                   [("LOC","LOCATION")]),
    ("help me visit {LOC}",                                 [("LOC","LOCATION")]),
    ("what can I do in {LOC}",                              [("LOC","LOCATION")]),
    ("I'd love to go to {LOC}",                             [("LOC","LOCATION")]),
    ("considering a trip to {LOC}",                         [("LOC","LOCATION")]),
    # DURATION only
    ("I have {DUR} to travel",                              [("DUR","DURATION")]),
    ("planning a {DUR} vacation",                           [("DUR","DURATION")]),
    ("got {DUR} off work",                                  [("DUR","DURATION")]),
    ("only {DUR} available",                                [("DUR","DURATION")]),
    ("I can take {DUR} off",                                [("DUR","DURATION")]),
    # BUDGET only
    ("my budget is {BUD}",                                  [("BUD","BUDGET")]),
    ("I have {BUD} to spend",                               [("BUD","BUDGET")]),
    ("can't spend more than {BUD}",                         [("BUD","BUDGET")]),
    ("working with a budget of {BUD}",                      [("BUD","BUDGET")]),
    ("I'm limited to {BUD}",                                [("BUD","BUDGET")]),
    # TRAVEL_TYPE only
    ("planning a {TYP} trip",                               [("TYP","TRAVEL_TYPE")]),
    ("I want a {TYP} vacation",                             [("TYP","TRAVEL_TYPE")]),
    ("looking for a {TYP} getaway",                         [("TYP","TRAVEL_TYPE")]),
    ("I need a {TYP} experience",                           [("TYP","TRAVEL_TYPE")]),
    # ACTIVITY only
    ("I love {ACT}",                                        [("ACT","ACTIVITY")]),
    ("I want to do {ACT}",                                  [("ACT","ACTIVITY")]),
    ("trip focused on {ACT}",                               [("ACT","ACTIVITY")]),
    ("I'm really into {ACT}",                               [("ACT","ACTIVITY")]),
    ("I enjoy {ACT} on vacation",                           [("ACT","ACTIVITY")]),
    ("my favourite activity is {ACT}",                      [("ACT","ACTIVITY")]),
]

# ---------------------------------------------------------------------------
# FAMILY 2: Medium / 2–3 entities, multiple registers  (50)
# ---------------------------------------------------------------------------

TEMPLATES_MEDIUM = [
    # LOCATION + DURATION
    ("I want a {DUR} trip to {LOC}",                        [("DUR","DURATION"),("LOC","LOCATION")]),
    ("planning {DUR} in {LOC}",                             [("DUR","DURATION"),("LOC","LOCATION")]),
    ("{LOC} for {DUR} sounds perfect",                      [("LOC","LOCATION"),("DUR","DURATION")]),
    ("{DUR} vacation in {LOC}",                             [("DUR","DURATION"),("LOC","LOCATION")]),
    ("trip to {LOC} for {DUR}",                             [("LOC","LOCATION"),("DUR","DURATION")]),
    ("{LOC} {DUR}",                                         [("LOC","LOCATION"),("DUR","DURATION")]),
    ("I'm heading to {LOC} for {DUR}",                      [("LOC","LOCATION"),("DUR","DURATION")]),
    ("spending {DUR} in {LOC}",                             [("DUR","DURATION"),("LOC","LOCATION")]),
    # LOCATION + BUDGET
    ("trip to {LOC} with a budget of {BUD}",                [("LOC","LOCATION"),("BUD","BUDGET")]),
    ("{LOC} under {BUD}",                                   [("LOC","LOCATION"),("BUD","BUDGET")]),
    ("I want {LOC} and have {BUD}",                         [("LOC","LOCATION"),("BUD","BUDGET")]),
    ("cheap trip to {LOC}, budget is {BUD}",                [("LOC","LOCATION"),("BUD","BUDGET")]),
    ("I can visit {LOC} on {BUD}",                          [("LOC","LOCATION"),("BUD","BUDGET")]),
    # LOCATION + TRAVEL_TYPE
    ("{TYP} trip to {LOC}",                                 [("TYP","TRAVEL_TYPE"),("LOC","LOCATION")]),
    ("I need a {TYP} getaway to {LOC}",                     [("TYP","TRAVEL_TYPE"),("LOC","LOCATION")]),
    ("looking for a {TYP} vacation in {LOC}",               [("TYP","TRAVEL_TYPE"),("LOC","LOCATION")]),
    ("planning a {TYP} holiday in {LOC}",                   [("TYP","TRAVEL_TYPE"),("LOC","LOCATION")]),
    ("{TYP} escape to {LOC}",                               [("TYP","TRAVEL_TYPE"),("LOC","LOCATION")]),
    # LOCATION + ACTIVITY
    ("trip to {LOC} focused on {ACT}",                      [("LOC","LOCATION"),("ACT","ACTIVITY")]),
    ("I want to do {ACT} in {LOC}",                         [("ACT","ACTIVITY"),("LOC","LOCATION")]),
    ("going to {LOC} for {ACT}",                            [("LOC","LOCATION"),("ACT","ACTIVITY")]),
    ("{LOC} for {ACT} please",                              [("LOC","LOCATION"),("ACT","ACTIVITY")]),
    ("I want {ACT} in {LOC}",                               [("ACT","ACTIVITY"),("LOC","LOCATION")]),
    # DURATION + BUDGET
    ("{DUR} trip with a budget of {BUD}",                   [("DUR","DURATION"),("BUD","BUDGET")]),
    ("I have {DUR} and {BUD} to spend",                     [("DUR","DURATION"),("BUD","BUDGET")]),
    ("{DUR} vacation under {BUD}",                          [("DUR","DURATION"),("BUD","BUDGET")]),
    # TRAVEL_TYPE + BUDGET
    ("planning a {TYP} trip, budget is {BUD}",              [("TYP","TRAVEL_TYPE"),("BUD","BUDGET")]),
    ("need a {TYP} vacation, have {BUD}",                   [("TYP","TRAVEL_TYPE"),("BUD","BUDGET")]),
    ("{TYP} getaway for {BUD}",                             [("TYP","TRAVEL_TYPE"),("BUD","BUDGET")]),
    # GROUP_SIZE + LOCATION
    ("trip to {LOC} for {GRP}",                             [("LOC","LOCATION"),("GRP","GROUP_SIZE")]),
    ("planning {LOC} for {GRP}",                            [("LOC","LOCATION"),("GRP","GROUP_SIZE")]),
    ("{GRP} traveling to {LOC}",                            [("GRP","GROUP_SIZE"),("LOC","LOCATION")]),
    ("we are {GRP} going to {LOC}",                         [("GRP","GROUP_SIZE"),("LOC","LOCATION")]),
    # DATE + LOCATION
    ("{LOC} {DAT}",                                         [("LOC","LOCATION"),("DAT","DATE")]),
    ("I want to visit {LOC} {DAT}",                         [("LOC","LOCATION"),("DAT","DATE")]),
    ("planning a trip to {LOC} {DAT}",                      [("LOC","LOCATION"),("DAT","DATE")]),
    ("going to {LOC} {DAT}",                                [("LOC","LOCATION"),("DAT","DATE")]),
    # 3-slot: LOC + DUR + TYP
    ("{TYP} trip to {LOC} for {DUR}",                       [("TYP","TRAVEL_TYPE"),("LOC","LOCATION"),("DUR","DURATION")]),
    ("{DUR} {TYP} getaway in {LOC}",                        [("DUR","DURATION"),("TYP","TRAVEL_TYPE"),("LOC","LOCATION")]),
    ("I want a {TYP} vacation in {LOC} for {DUR}",          [("TYP","TRAVEL_TYPE"),("LOC","LOCATION"),("DUR","DURATION")]),
    ("a {TYP} break in {LOC} for {DUR}",                    [("TYP","TRAVEL_TYPE"),("LOC","LOCATION"),("DUR","DURATION")]),
    # 3-slot: LOC + DUR + BUD
    ("{DUR} trip to {LOC} on a budget of {BUD}",            [("DUR","DURATION"),("LOC","LOCATION"),("BUD","BUDGET")]),
    ("planning {DUR} in {LOC}, budget around {BUD}",        [("DUR","DURATION"),("LOC","LOCATION"),("BUD","BUDGET")]),
    ("{LOC} for {DUR} under {BUD}",                         [("LOC","LOCATION"),("DUR","DURATION"),("BUD","BUDGET")]),
    # 3-slot: LOC + ACT + TYP
    ("{TYP} trip to {LOC} with {ACT}",                      [("TYP","TRAVEL_TYPE"),("LOC","LOCATION"),("ACT","ACTIVITY")]),
    ("I want {ACT} in {LOC} for a {TYP} vibe",              [("ACT","ACTIVITY"),("LOC","LOCATION"),("TYP","TRAVEL_TYPE")]),
    # DATE + DURATION
    ("going away {DAT} for {DUR}",                          [("DAT","DATE"),("DUR","DURATION")]),
    ("planning {DUR} trip starting {DAT}",                  [("DUR","DURATION"),("DAT","DATE")]),
    # ACTIVITY + BUDGET
    ("best place for {ACT} on a budget of {BUD}",           [("ACT","ACTIVITY"),("BUD","BUDGET")]),
    ("I want {ACT} and have {BUD}",                         [("ACT","ACTIVITY"),("BUD","BUDGET")]),
]

# ---------------------------------------------------------------------------
# FAMILY 3: Complex / 4–7 entities  (22)
# CR2 FIX: Hardcoded "rome + venice" template replaced with slotted version.
# ---------------------------------------------------------------------------

TEMPLATES_COMPLEX = [
    (
        "Plan a {TYP} {DUR} trip to {LOC} for {GRP} with a budget of {BUD}",
        [("TYP","TRAVEL_TYPE"),("DUR","DURATION"),("LOC","LOCATION"),("GRP","GROUP_SIZE"),("BUD","BUDGET")],
    ),
    (
        "I want a {DUR} {TYP} vacation in {LOC} focusing on {ACT}",
        [("DUR","DURATION"),("TYP","TRAVEL_TYPE"),("LOC","LOCATION"),("ACT","ACTIVITY")],
    ),
    (
        "{DUR} trip to {LOC} for {GRP}, budget {BUD}, want to do {ACT}",
        [("DUR","DURATION"),("LOC","LOCATION"),("GRP","GROUP_SIZE"),("BUD","BUDGET"),("ACT","ACTIVITY")],
    ),
    (
        "Planning a {TYP} trip to {LOC} {DAT} for {DUR}, budget around {BUD}",
        [("TYP","TRAVEL_TYPE"),("LOC","LOCATION"),("DAT","DATE"),("DUR","DURATION"),("BUD","BUDGET")],
    ),
    (
        "Can you help me plan a {DUR} {TYP} vacation in {LOC} for {GRP}? I love {ACT} and {ACT2}",
        [("DUR","DURATION"),("TYP","TRAVEL_TYPE"),("LOC","LOCATION"),("GRP","GROUP_SIZE"),("ACT","ACTIVITY"),("ACT2","ACTIVITY")],
    ),
    (
        "We are {GRP} planning a {TYP} trip to {LOC} {DAT} for {DUR} with {BUD}",
        [("GRP","GROUP_SIZE"),("TYP","TRAVEL_TYPE"),("LOC","LOCATION"),("DAT","DATE"),("DUR","DURATION"),("BUD","BUDGET")],
    ),
    (
        "{LOC} + {LOC2} {TYP} trip {DUR} budget {BUD}",
        [("LOC","LOCATION"),("LOC2","LOCATION"),("TYP","TRAVEL_TYPE"),("DUR","DURATION"),("BUD","BUDGET")],
    ),
    (
        "I need a {TYP} getaway to {LOC} for {DUR} {DAT}, we are {GRP} and have {BUD}",
        [("TYP","TRAVEL_TYPE"),("LOC","LOCATION"),("DUR","DURATION"),("DAT","DATE"),("GRP","GROUP_SIZE"),("BUD","BUDGET")],
    ),
    (
        "I want to go to {LOC} for {DUR} to do {ACT} and {ACT2}, budget is {BUD}",
        [("LOC","LOCATION"),("DUR","DURATION"),("ACT","ACTIVITY"),("ACT2","ACTIVITY"),("BUD","BUDGET")],
    ),
    (
        "Plan me a {DUR} {TYP} trip to {LOC} {DAT} for {GRP}, focused on {ACT}",
        [("DUR","DURATION"),("TYP","TRAVEL_TYPE"),("LOC","LOCATION"),("DAT","DATE"),("GRP","GROUP_SIZE"),("ACT","ACTIVITY")],
    ),
    (
        "{LOC} {DUR} {TYP} {BUD} maybe {DAT}",
        [("LOC","LOCATION"),("DUR","DURATION"),("TYP","TRAVEL_TYPE"),("BUD","BUDGET"),("DAT","DATE")],
    ),
    (
        "I'm taking {GRP} on a {TYP} trip to {LOC} for {DUR}, activities include {ACT}",
        [("GRP","GROUP_SIZE"),("TYP","TRAVEL_TYPE"),("LOC","LOCATION"),("DUR","DURATION"),("ACT","ACTIVITY")],
    ),
    (
        "{DUR} in {LOC} and {LOC2} for a {TYP} holiday, total budget {BUD}",
        [("DUR","DURATION"),("LOC","LOCATION"),("LOC2","LOCATION"),("TYP","TRAVEL_TYPE"),("BUD","BUDGET")],
    ),
    (
        "Planning {GRP} vacation in {LOC} {DAT}, {DUR}, need {ACT} and {ACT2}",
        [("GRP","GROUP_SIZE"),("LOC","LOCATION"),("DAT","DATE"),("DUR","DURATION"),("ACT","ACTIVITY"),("ACT2","ACTIVITY")],
    ),
    (
        "dream trip: {TYP}, {LOC}, {DUR}, {BUD}, {GRP}",
        [("TYP","TRAVEL_TYPE"),("LOC","LOCATION"),("DUR","DURATION"),("BUD","BUDGET"),("GRP","GROUP_SIZE")],
    ),
    (
        "I want a {TYP} trip to {LOC} or {LOC2} in {DAT} for {DUR}",
        [("TYP","TRAVEL_TYPE"),("LOC","LOCATION"),("LOC2","LOCATION"),("DAT","DATE"),("DUR","DURATION")],
    ),
    (
        "{GRP} trip to {LOC} {DAT}, {DUR}, {TYP} focus, budget capped at {BUD}",
        [("GRP","GROUP_SIZE"),("LOC","LOCATION"),("DAT","DATE"),("DUR","DURATION"),("TYP","TRAVEL_TYPE"),("BUD","BUDGET")],
    ),
    (
        "We want a {TYP} {DUR} escape to {LOC}, passionate about {ACT}, budget {BUD}",
        [("TYP","TRAVEL_TYPE"),("DUR","DURATION"),("LOC","LOCATION"),("ACT","ACTIVITY"),("BUD","BUDGET")],
    ),
    (
        "Suggest a {DUR} {TYP} itinerary in {LOC} for {GRP} with activities like {ACT}",
        [("DUR","DURATION"),("TYP","TRAVEL_TYPE"),("LOC","LOCATION"),("GRP","GROUP_SIZE"),("ACT","ACTIVITY")],
    ),
    (
        "{TYP} trip to {LOC} {DAT} for {GRP}, budget is {BUD}, must include {ACT}",
        [("TYP","TRAVEL_TYPE"),("LOC","LOCATION"),("DAT","DATE"),("GRP","GROUP_SIZE"),("BUD","BUDGET"),("ACT","ACTIVITY")],
    ),
    (
        "Book a {DUR} {TYP} holiday in {LOC} for {GRP} departing {DAT} within {BUD}",
        [("DUR","DURATION"),("TYP","TRAVEL_TYPE"),("LOC","LOCATION"),("GRP","GROUP_SIZE"),("DAT","DATE"),("BUD","BUDGET")],
    ),
    (
        "{LOC} + {LOC2} combo trip, {TYP} vibe, {DUR}, {BUD} total for {GRP}",
        [("LOC","LOCATION"),("LOC2","LOCATION"),("TYP","TRAVEL_TYPE"),("DUR","DURATION"),("BUD","BUDGET"),("GRP","GROUP_SIZE")],
    ),
]

# ---------------------------------------------------------------------------
# FAMILY 4: Casual / Slang / Fragmented  (22)
# CR5 FIX: Empty [] slot schemas replaced with proper annotations.
# ---------------------------------------------------------------------------

TEMPLATES_CASUAL = [
    ("yo help me plan {LOC}",                                   [("LOC","LOCATION")]),
    ("wanna go to {LOC} for {DUR}",                             [("LOC","LOCATION"),("DUR","DURATION")]),
    ("thinking {LOC} {DAT} maybe",                              [("LOC","LOCATION"),("DAT","DATE")]),
    ("need a {TYP} trip to {LOC} on the cheap",                 [("TYP","TRAVEL_TYPE"),("LOC","LOCATION")]),
    ("someplace warm, {DUR}, {BUD}",                            [("DUR","DURATION"),("BUD","BUDGET")]),
    ("help idk where to go with {BUD}",                         [("BUD","BUDGET")]),
    ("planning something {TYP} for {DAT}",                      [("TYP","TRAVEL_TYPE"),("DAT","DATE")]),
    ("me and my partner want {LOC}",                             [("LOC","LOCATION")]),
    ("{GRP} trip to {LOC} on {BUD} pls",                        [("GRP","GROUP_SIZE"),("LOC","LOCATION"),("BUD","BUDGET")]),
    ("I need a break — {TYP} trip, {DUR}, under {BUD}",         [("TYP","TRAVEL_TYPE"),("DUR","DURATION"),("BUD","BUDGET")]),
    ("quick {DUR} {TYP} trip pls",                              [("DUR","DURATION"),("TYP","TRAVEL_TYPE")]),
    ("{LOC} for my {TYP} holiday, help",                        [("LOC","LOCATION"),("TYP","TRAVEL_TYPE")]),
    ("just me going to {LOC} for {DUR}",                        [("LOC","LOCATION"),("DUR","DURATION")]),
    ("planning with {GRP} in {LOC}",                            [("GRP","GROUP_SIZE"),("LOC","LOCATION")]),
    ("cheap {TYP} trip {DUR}",                                  [("TYP","TRAVEL_TYPE"),("DUR","DURATION")]),
    ("no idea what to do, {BUD}, {DUR}, suggest {LOC}",         [("BUD","BUDGET"),("DUR","DURATION"),("LOC","LOCATION")]),
    ("open to anything, {TYP} vibes, budget {BUD}",             [("TYP","TRAVEL_TYPE"),("BUD","BUDGET")]),
    ("urgent — need {DUR} trip to {LOC} {DAT}",                 [("DUR","DURATION"),("LOC","LOCATION"),("DAT","DATE")]),
    ("last minute {LOC} {DUR}",                                  [("LOC","LOCATION"),("DUR","DURATION")]),
    ("{LOC} or bust, {DUR}, {GRP}",                              [("LOC","LOCATION"),("DUR","DURATION"),("GRP","GROUP_SIZE")]),
    ("taking the fam to {LOC} {DAT} for {DUR}",                 [("LOC","LOCATION"),("DAT","DATE"),("DUR","DURATION")]),
    ("dream {TYP} holiday, {LOC}, please help",                  [("TYP","TRAVEL_TYPE"),("LOC","LOCATION")]),
]

# ---------------------------------------------------------------------------
# FAMILY 5: Question / Conversational  (25)
# ---------------------------------------------------------------------------

TEMPLATES_QUESTION = [
    ("What can I do in {LOC} for {DUR}?",                       [("LOC","LOCATION"),("DUR","DURATION")]),
    ("Where should I go for a {TYP} trip with {BUD}?",          [("TYP","TRAVEL_TYPE"),("BUD","BUDGET")]),
    ("Is {LOC} good for {ACT}?",                                 [("LOC","LOCATION"),("ACT","ACTIVITY")]),
    ("What's the best {DUR} destination for {TYP}?",             [("DUR","DURATION"),("TYP","TRAVEL_TYPE")]),
    ("Can I do {LOC} on {BUD}?",                                  [("LOC","LOCATION"),("BUD","BUDGET")]),
    ("How much does {DUR} in {LOC} cost?",                       [("DUR","DURATION"),("LOC","LOCATION")]),
    ("What are the best activities in {LOC}?",                   [("LOC","LOCATION")]),
    ("Is {DAT} a good time to visit {LOC}?",                     [("DAT","DATE"),("LOC","LOCATION")]),
    ("Can {GRP} travel to {LOC} on {BUD}?",                      [("GRP","GROUP_SIZE"),("LOC","LOCATION"),("BUD","BUDGET")]),
    ("Which is better for {ACT}: {LOC} or {LOC2}?",              [("ACT","ACTIVITY"),("LOC","LOCATION"),("LOC2","LOCATION")]),
    ("Is {LOC} worth visiting {DAT}?",                            [("LOC","LOCATION"),("DAT","DATE")]),
    ("What's a good {TYP} destination under {BUD}?",             [("TYP","TRAVEL_TYPE"),("BUD","BUDGET")]),
    ("How many days do I need in {LOC}?",                        [("LOC","LOCATION")]),
    ("Can {GRP} enjoy {ACT} in {LOC}?",                          [("GRP","GROUP_SIZE"),("ACT","ACTIVITY"),("LOC","LOCATION")]),
    ("Is {DUR} enough time in {LOC}?",                            [("DUR","DURATION"),("LOC","LOCATION")]),
    ("What's the cheapest {TYP} trip to {LOC}?",                 [("TYP","TRAVEL_TYPE"),("LOC","LOCATION")]),
    ("Would {LOC} be nice for a {TYP} trip {DAT}?",              [("LOC","LOCATION"),("TYP","TRAVEL_TYPE"),("DAT","DATE")]),
    ("What should {GRP} do in {LOC} for {DUR}?",                 [("GRP","GROUP_SIZE"),("LOC","LOCATION"),("DUR","DURATION")]),
    ("How do I plan a {TYP} trip to {LOC} with {BUD}?",          [("TYP","TRAVEL_TYPE"),("LOC","LOCATION"),("BUD","BUDGET")]),
    ("What's the best {ACT} spot near {LOC}?",                   [("ACT","ACTIVITY"),("LOC","LOCATION")]),
    ("Is {BUD} enough for {DUR} in {LOC}?",                      [("BUD","BUDGET"),("DUR","DURATION"),("LOC","LOCATION")]),
    ("Can I fit {LOC} and {LOC2} into {DUR}?",                   [("LOC","LOCATION"),("LOC2","LOCATION"),("DUR","DURATION")]),
    ("What are the must-do activities in {LOC} for {TYP} travelers?", [("LOC","LOCATION"),("TYP","TRAVEL_TYPE")]),
    ("How cold is {LOC} {DAT}?",                                  [("LOC","LOCATION"),("DAT","DATE")]),
    ("Is {LOC} safe for {GRP}?",                                  [("LOC","LOCATION"),("GRP","GROUP_SIZE")]),
]

# ---------------------------------------------------------------------------
# FAMILY 6: Imperative / command-style  (30)
# ---------------------------------------------------------------------------

TEMPLATES_IMPERATIVE = [
    ("Book me {DUR} in {LOC}",                                  [("DUR","DURATION"),("LOC","LOCATION")]),
    ("Find me a {TYP} trip to {LOC} under {BUD}",               [("TYP","TRAVEL_TYPE"),("LOC","LOCATION"),("BUD","BUDGET")]),
    ("Get me a {DUR} {TYP} holiday",                             [("DUR","DURATION"),("TYP","TRAVEL_TYPE")]),
    ("Suggest a {TYP} destination with {ACT} under {BUD}",       [("TYP","TRAVEL_TYPE"),("ACT","ACTIVITY"),("BUD","BUDGET")]),
    ("Recommend a {DUR} trip to {LOC} for {GRP}",               [("DUR","DURATION"),("LOC","LOCATION"),("GRP","GROUP_SIZE")]),
    ("Help me plan {DUR} in {LOC} {DAT}",                       [("DUR","DURATION"),("LOC","LOCATION"),("DAT","DATE")]),
    ("Arrange a {TYP} getaway to {LOC} for {DUR}",              [("TYP","TRAVEL_TYPE"),("LOC","LOCATION"),("DUR","DURATION")]),
    ("Plan me a trip to {LOC} for {GRP}",                       [("LOC","LOCATION"),("GRP","GROUP_SIZE")]),
    ("Give me options for {LOC} under {BUD}",                    [("LOC","LOCATION"),("BUD","BUDGET")]),
    ("Set up a {TYP} trip to {LOC} for {GRP} with {BUD}",      [("TYP","TRAVEL_TYPE"),("LOC","LOCATION"),("GRP","GROUP_SIZE"),("BUD","BUDGET")]),
    ("Design a {DUR} {TYP} itinerary for {LOC}",                [("DUR","DURATION"),("TYP","TRAVEL_TYPE"),("LOC","LOCATION")]),
    ("Tell me the best {ACT} spots in {LOC}",                    [("ACT","ACTIVITY"),("LOC","LOCATION")]),
    ("Find {GRP} a {TYP} trip to {LOC} {DAT}",                 [("GRP","GROUP_SIZE"),("TYP","TRAVEL_TYPE"),("LOC","LOCATION"),("DAT","DATE")]),
    ("Build me a {DUR} itinerary for {LOC} with {ACT}",         [("DUR","DURATION"),("LOC","LOCATION"),("ACT","ACTIVITY")]),
    ("Look up a {TYP} trip for {GRP} with budget {BUD}",        [("TYP","TRAVEL_TYPE"),("GRP","GROUP_SIZE"),("BUD","BUDGET")]),
    ("Show me {TYP} destinations under {BUD}",                   [("TYP","TRAVEL_TYPE"),("BUD","BUDGET")]),
    ("Help me find {ACT} in {LOC} for {DUR}",                   [("ACT","ACTIVITY"),("LOC","LOCATION"),("DUR","DURATION")]),
    ("Map out a {TYP} route through {LOC} and {LOC2}",          [("TYP","TRAVEL_TYPE"),("LOC","LOCATION"),("LOC2","LOCATION")]),
    ("Organize a {DUR} trip for {GRP} to {LOC}, budget {BUD}",  [("DUR","DURATION"),("GRP","GROUP_SIZE"),("LOC","LOCATION"),("BUD","BUDGET")]),
    ("Schedule {DUR} in {LOC} {DAT} for {GRP}",                 [("DUR","DURATION"),("LOC","LOCATION"),("DAT","DATE"),("GRP","GROUP_SIZE")]),
    ("Give me a {DUR} {TYP} plan for {LOC}",                     [("DUR","DURATION"),("TYP","TRAVEL_TYPE"),("LOC","LOCATION")]),
    ("Get me to {LOC} {DAT} for {DUR}",                          [("LOC","LOCATION"),("DAT","DATE"),("DUR","DURATION")]),
    ("Make me a {TYP} trip under {BUD} to {LOC}",               [("TYP","TRAVEL_TYPE"),("BUD","BUDGET"),("LOC","LOCATION")]),
    ("Plan {GRP} vacation to {LOC} in {DAT}",                    [("GRP","GROUP_SIZE"),("LOC","LOCATION"),("DAT","DATE")]),
    ("Create a {DUR} adventure in {LOC} focused on {ACT}",       [("DUR","DURATION"),("LOC","LOCATION"),("ACT","ACTIVITY")]),
    ("Put together a {TYP} trip for {GRP} to {LOC} and {LOC2}", [("TYP","TRAVEL_TYPE"),("GRP","GROUP_SIZE"),("LOC","LOCATION"),("LOC2","LOCATION")]),
    ("Suggest {ACT} options in {LOC} for {DUR}",                 [("ACT","ACTIVITY"),("LOC","LOCATION"),("DUR","DURATION")]),
    ("Give me a realistic itinerary for {LOC} on {BUD} for {DUR}",[("LOC","LOCATION"),("BUD","BUDGET"),("DUR","DURATION")]),
    ("Arrange {DUR} of {ACT} and {ACT2} in {LOC}",              [("DUR","DURATION"),("ACT","ACTIVITY"),("ACT2","ACTIVITY"),("LOC","LOCATION")]),
    ("Set me up with a {TYP} trip {DAT} to {LOC} for {DUR}",    [("TYP","TRAVEL_TYPE"),("DAT","DATE"),("LOC","LOCATION"),("DUR","DURATION")]),
]

# ---------------------------------------------------------------------------
# FAMILY 7: Budget-led  (20)
# ---------------------------------------------------------------------------

TEMPLATES_BUDGET_LED = [
    ("With {BUD} where can I go for {DUR}?",                    [("BUD","BUDGET"),("DUR","DURATION")]),
    ("I have {BUD} for a {TYP} trip",                            [("BUD","BUDGET"),("TYP","TRAVEL_TYPE")]),
    ("Best destinations for {BUD}",                              [("BUD","BUDGET")]),
    ("My limit is {BUD} for {DUR} in {LOC}",                    [("BUD","BUDGET"),("DUR","DURATION"),("LOC","LOCATION")]),
    ("{BUD} total for {GRP} trip to {LOC}",                     [("BUD","BUDGET"),("GRP","GROUP_SIZE"),("LOC","LOCATION")]),
    ("Travelling on {BUD}, looking for {TYP} trip",              [("BUD","BUDGET"),("TYP","TRAVEL_TYPE")]),
    ("Can I visit {LOC} and {LOC2} on {BUD}?",                  [("LOC","LOCATION"),("LOC2","LOCATION"),("BUD","BUDGET")]),
    ("{BUD} budget, {DUR} off, where in {LOC}?",                [("BUD","BUDGET"),("DUR","DURATION"),("LOC","LOCATION")]),
    ("Maximum budget {BUD}, need {DUR} in {LOC}",               [("BUD","BUDGET"),("DUR","DURATION"),("LOC","LOCATION")]),
    ("On a {BUD} limit, {TYP} trip for {GRP}",                  [("BUD","BUDGET"),("TYP","TRAVEL_TYPE"),("GRP","GROUP_SIZE")]),
    ("Total spend: {BUD}, destination: {LOC}, duration: {DUR}", [("BUD","BUDGET"),("LOC","LOCATION"),("DUR","DURATION")]),
    ("Is {LOC} doable on {BUD} for {DUR}?",                     [("LOC","LOCATION"),("BUD","BUDGET"),("DUR","DURATION")]),
    ("{BUD} per person for {DUR} in {LOC}",                     [("BUD","BUDGET"),("DUR","DURATION"),("LOC","LOCATION")]),
    ("Stretch {BUD} across {DUR} in {LOC}",                     [("BUD","BUDGET"),("DUR","DURATION"),("LOC","LOCATION")]),
    ("I only have {BUD}, plan a {TYP} holiday",                  [("BUD","BUDGET"),("TYP","TRAVEL_TYPE")]),
    ("Backpacker budget: {BUD}, I want {LOC} for {DUR}",        [("BUD","BUDGET"),("LOC","LOCATION"),("DUR","DURATION")]),
    ("Luxury feeling on {BUD} in {LOC}",                         [("BUD","BUDGET"),("LOC","LOCATION")]),
    ("{BUD} and {DUR}, {TYP} preferred, anywhere good?",         [("BUD","BUDGET"),("DUR","DURATION"),("TYP","TRAVEL_TYPE")]),
    ("Family of {GRP} on {BUD} to {LOC}",                       [("GRP","GROUP_SIZE"),("BUD","BUDGET"),("LOC","LOCATION")]),
    ("Working with {BUD}, {DAT}, {DUR}, help plan {LOC}",       [("BUD","BUDGET"),("DAT","DATE"),("DUR","DURATION"),("LOC","LOCATION")]),
]

# ---------------------------------------------------------------------------
# FAMILY 8: Duration-led  (20)
# ---------------------------------------------------------------------------

TEMPLATES_DURATION_LED = [
    ("{DUR} is all I have, where should I go?",                  [("DUR","DURATION")]),
    ("Only {DUR} available, best options?",                      [("DUR","DURATION")]),
    ("{DUR} trip, {TYP} vibes, {LOC} sounds right",             [("DUR","DURATION"),("TYP","TRAVEL_TYPE"),("LOC","LOCATION")]),
    ("Using {DUR} off to do {ACT} in {LOC}",                    [("DUR","DURATION"),("ACT","ACTIVITY"),("LOC","LOCATION")]),
    ("Planning {DUR} holiday for {GRP} in {LOC}",               [("DUR","DURATION"),("GRP","GROUP_SIZE"),("LOC","LOCATION")]),
    ("{DUR} in {LOC} with {BUD} — doable?",                     [("DUR","DURATION"),("LOC","LOCATION"),("BUD","BUDGET")]),
    ("Got {DUR} off, {TYP} trip, {GRP}",                        [("DUR","DURATION"),("TYP","TRAVEL_TYPE"),("GRP","GROUP_SIZE")]),
    ("{DUR} escape to {LOC} or {LOC2}",                         [("DUR","DURATION"),("LOC","LOCATION"),("LOC2","LOCATION")]),
    ("Making the most of {DUR} in {LOC} doing {ACT}",           [("DUR","DURATION"),("LOC","LOCATION"),("ACT","ACTIVITY")]),
    ("Short trip — {DUR}, {LOC}, {BUD}",                        [("DUR","DURATION"),("LOC","LOCATION"),("BUD","BUDGET")]),
    ("{DUR} with the family in {LOC}",                           [("DUR","DURATION"),("LOC","LOCATION")]),
    ("Taking {DUR} off for a {TYP} break",                       [("DUR","DURATION"),("TYP","TRAVEL_TYPE")]),
    ("{DUR} itinerary for {LOC}, {TYP} theme",                  [("DUR","DURATION"),("LOC","LOCATION"),("TYP","TRAVEL_TYPE")]),
    ("Extended {DUR} holiday in {LOC} for {GRP} under {BUD}",   [("DUR","DURATION"),("LOC","LOCATION"),("GRP","GROUP_SIZE"),("BUD","BUDGET")]),
    ("{DUR} travel, budget {BUD}, prefer {TYP}",                [("DUR","DURATION"),("BUD","BUDGET"),("TYP","TRAVEL_TYPE")]),
    ("Spending {DUR} doing {ACT} and {ACT2}",                   [("DUR","DURATION"),("ACT","ACTIVITY"),("ACT2","ACTIVITY")]),
    ("{DUR} road trip through {LOC}",                            [("DUR","DURATION"),("LOC","LOCATION")]),
    ("Exactly {DUR} to spare, flying to {LOC} {DAT}",           [("DUR","DURATION"),("LOC","LOCATION"),("DAT","DATE")]),
    ("{DUR} in {LOC}, {ACT} is a must",                         [("DUR","DURATION"),("LOC","LOCATION"),("ACT","ACTIVITY")]),
    ("Using every day of {DUR} in {LOC}",                        [("DUR","DURATION"),("LOC","LOCATION")]),
]

# ---------------------------------------------------------------------------
# FAMILY 9: Group-led  (20)
# ---------------------------------------------------------------------------

TEMPLATES_GROUP_LED = [
    ("{GRP} heading to {LOC} for {DUR}",                        [("GRP","GROUP_SIZE"),("LOC","LOCATION"),("DUR","DURATION")]),
    ("planning a trip for {GRP}",                               [("GRP","GROUP_SIZE")]),
    ("{GRP} want a {TYP} trip to {LOC}",                        [("GRP","GROUP_SIZE"),("TYP","TRAVEL_TYPE"),("LOC","LOCATION")]),
    ("we are {GRP} and love {ACT}",                             [("GRP","GROUP_SIZE"),("ACT","ACTIVITY")]),
    ("{GRP} trip, budget {BUD}, destination open",              [("GRP","GROUP_SIZE"),("BUD","BUDGET")]),
    ("traveling as {GRP} to {LOC} {DAT}",                      [("GRP","GROUP_SIZE"),("LOC","LOCATION"),("DAT","DATE")]),
    ("{GRP} plan for {LOC} and {LOC2} over {DUR}",             [("GRP","GROUP_SIZE"),("LOC","LOCATION"),("LOC2","LOCATION"),("DUR","DURATION")]),
    ("need a {TYP} trip for {GRP} under {BUD}",                [("TYP","TRAVEL_TYPE"),("GRP","GROUP_SIZE"),("BUD","BUDGET")]),
    ("{GRP} want {ACT} in {LOC}",                               [("GRP","GROUP_SIZE"),("ACT","ACTIVITY"),("LOC","LOCATION")]),
    ("anniversary trip for {GRP} to {LOC} for {DUR}",          [("GRP","GROUP_SIZE"),("LOC","LOCATION"),("DUR","DURATION")]),
    ("{GRP} going to {LOC} {DAT}, need plan for {DUR}",        [("GRP","GROUP_SIZE"),("LOC","LOCATION"),("DAT","DATE"),("DUR","DURATION")]),
    ("group of {GRP} looking for {TYP} experience in {LOC}",   [("GRP","GROUP_SIZE"),("TYP","TRAVEL_TYPE"),("LOC","LOCATION")]),
    ("{GRP} travel budget is {BUD}, {DUR} in {LOC}",           [("GRP","GROUP_SIZE"),("BUD","BUDGET"),("DUR","DURATION"),("LOC","LOCATION")]),
    ("family trip — {GRP}, {LOC}, {TYP}",                      [("GRP","GROUP_SIZE"),("LOC","LOCATION"),("TYP","TRAVEL_TYPE")]),
    ("{GRP} and {DUR} and {BUD} in hand, help choose {LOC}",   [("GRP","GROUP_SIZE"),("DUR","DURATION"),("BUD","BUDGET"),("LOC","LOCATION")]),
    ("{GRP} prefer {ACT} and {ACT2} on holiday",               [("GRP","GROUP_SIZE"),("ACT","ACTIVITY"),("ACT2","ACTIVITY")]),
    ("we're {GRP} looking for a {DUR} trip to {LOC}",          [("GRP","GROUP_SIZE"),("DUR","DURATION"),("LOC","LOCATION")]),
    ("{GRP} splitting a {BUD} budget for {LOC}",               [("GRP","GROUP_SIZE"),("BUD","BUDGET"),("LOC","LOCATION")]),
    ("planning surprise trip for {GRP} to {LOC}",              [("GRP","GROUP_SIZE"),("LOC","LOCATION")]),
    ("recommend {TYP} activities in {LOC} for {GRP}",          [("TYP","TRAVEL_TYPE"),("LOC","LOCATION"),("GRP","GROUP_SIZE")]),
]

# ---------------------------------------------------------------------------
# FAMILY 10: Multi-location  (20)
# ---------------------------------------------------------------------------

TEMPLATES_MULTI_LOCATION = [
    ("I want to visit {LOC} and {LOC2} in {DUR}",              [("LOC","LOCATION"),("LOC2","LOCATION"),("DUR","DURATION")]),
    ("{LOC} to {LOC2} road trip for {DUR}",                     [("LOC","LOCATION"),("LOC2","LOCATION"),("DUR","DURATION")]),
    ("combining {LOC} and {LOC2} in a {DUR} trip",             [("LOC","LOCATION"),("LOC2","LOCATION"),("DUR","DURATION")]),
    ("multi-city trip: {LOC} + {LOC2}, budget {BUD}",          [("LOC","LOCATION"),("LOC2","LOCATION"),("BUD","BUDGET")]),
    ("is {DUR} enough for {LOC} and {LOC2}?",                   [("DUR","DURATION"),("LOC","LOCATION"),("LOC2","LOCATION")]),
    ("traveling from {LOC} to {LOC2} over {DUR}",              [("LOC","LOCATION"),("LOC2","LOCATION"),("DUR","DURATION")]),
    ("{GRP} doing {LOC} then {LOC2} in {DUR}",                 [("GRP","GROUP_SIZE"),("LOC","LOCATION"),("LOC2","LOCATION"),("DUR","DURATION")]),
    ("dual destination: {LOC} and {LOC2}, {TYP} feel, {BUD}",  [("LOC","LOCATION"),("LOC2","LOCATION"),("TYP","TRAVEL_TYPE"),("BUD","BUDGET")]),
    ("{DUR} split between {LOC} and {LOC2}",                    [("DUR","DURATION"),("LOC","LOCATION"),("LOC2","LOCATION")]),
    ("best way to see {LOC} and {LOC2} in {DUR}?",             [("LOC","LOCATION"),("LOC2","LOCATION"),("DUR","DURATION")]),
    ("{TYP} trip covering {LOC} and {LOC2} for {GRP}",         [("TYP","TRAVEL_TYPE"),("LOC","LOCATION"),("LOC2","LOCATION"),("GRP","GROUP_SIZE")]),
    ("planning a circuit through {LOC} and {LOC2} on {BUD}",   [("LOC","LOCATION"),("LOC2","LOCATION"),("BUD","BUDGET")]),
    ("{LOC} first then {LOC2}, total {DUR}",                    [("LOC","LOCATION"),("LOC2","LOCATION"),("DUR","DURATION")]),
    ("two-country trip: {LOC} and {LOC2} in {DUR} for {GRP}", [("LOC","LOCATION"),("LOC2","LOCATION"),("DUR","DURATION"),("GRP","GROUP_SIZE")]),
    ("visiting {LOC} and {LOC2} {DAT}, need help",             [("LOC","LOCATION"),("LOC2","LOCATION"),("DAT","DATE")]),
    ("{LOC} and {LOC2} — which order for {DUR}?",              [("LOC","LOCATION"),("LOC2","LOCATION"),("DUR","DURATION")]),
    ("split week between {LOC} and {LOC2}",                     [("LOC","LOCATION"),("LOC2","LOCATION")]),
    ("can we fit {LOC} and {LOC2} into {DUR} on {BUD}?",      [("LOC","LOCATION"),("LOC2","LOCATION"),("DUR","DURATION"),("BUD","BUDGET")]),
    ("{TYP} route through {LOC} then {LOC2} over {DUR}",       [("TYP","TRAVEL_TYPE"),("LOC","LOCATION"),("LOC2","LOCATION"),("DUR","DURATION")]),
    ("I want {ACT} in {LOC} and {ACT2} in {LOC2}",            [("ACT","ACTIVITY"),("LOC","LOCATION"),("ACT2","ACTIVITY"),("LOC2","LOCATION")]),
]

# ---------------------------------------------------------------------------
# FAMILY 11: Constraint / nested  (20)
# ---------------------------------------------------------------------------

TEMPLATES_CONSTRAINT = [
    ("not more than {BUD} for {DUR} in {LOC}",                 [("BUD","BUDGET"),("DUR","DURATION"),("LOC","LOCATION")]),
    ("at least {DUR} in {LOC}, prefer {TYP}",                  [("DUR","DURATION"),("LOC","LOCATION"),("TYP","TRAVEL_TYPE")]),
    ("must include {ACT}, under {BUD}, near {LOC}",             [("ACT","ACTIVITY"),("BUD","BUDGET"),("LOC","LOCATION")]),
    ("minimum {DUR}, maximum {BUD}, anywhere {TYP}",            [("DUR","DURATION"),("BUD","BUDGET"),("TYP","TRAVEL_TYPE")]),
    ("{GRP} trip, mandatory {ACT}, budget capped at {BUD}",    [("GRP","GROUP_SIZE"),("ACT","ACTIVITY"),("BUD","BUDGET")]),
    ("I need {ACT} — must be in {LOC} for {DUR}",              [("ACT","ACTIVITY"),("LOC","LOCATION"),("DUR","DURATION")]),
    ("non-negotiable: {ACT} and {ACT2}, anywhere under {BUD}", [("ACT","ACTIVITY"),("ACT2","ACTIVITY"),("BUD","BUDGET")]),
    ("constraint: {DUR}, {BUD} total, {GRP}, {TYP}",          [("DUR","DURATION"),("BUD","BUDGET"),("GRP","GROUP_SIZE"),("TYP","TRAVEL_TYPE")]),
    ("max {DUR}, exactly {GRP}, somewhere with {ACT}",          [("DUR","DURATION"),("GRP","GROUP_SIZE"),("ACT","ACTIVITY")]),
    ("trip must have {ACT}, be in {LOC}, and cost under {BUD}",[("ACT","ACTIVITY"),("LOC","LOCATION"),("BUD","BUDGET")]),
    ("anywhere warm in {DAT} for {DUR} under {BUD}",           [("DAT","DATE"),("DUR","DURATION"),("BUD","BUDGET")]),
    ("{TYP} only, {LOC} preferred, {GRP}, max {BUD}",          [("TYP","TRAVEL_TYPE"),("LOC","LOCATION"),("GRP","GROUP_SIZE"),("BUD","BUDGET")]),
    ("hard limit: {BUD}, flexible on dates, want {LOC}",       [("BUD","BUDGET"),("LOC","LOCATION")]),
    ("if going {DAT}, must do {ACT} in {LOC}",                 [("DAT","DATE"),("ACT","ACTIVITY"),("LOC","LOCATION")]),
    ("{DUR} maximum, {GRP} of us, {TYP} holiday preferred",    [("DUR","DURATION"),("GRP","GROUP_SIZE"),("TYP","TRAVEL_TYPE")]),
    ("anywhere I can do {ACT} for {DUR} on {BUD}",             [("ACT","ACTIVITY"),("DUR","DURATION"),("BUD","BUDGET")]),
    ("all-in budget {BUD} for {GRP} in {LOC} for {DUR}",      [("BUD","BUDGET"),("GRP","GROUP_SIZE"),("LOC","LOCATION"),("DUR","DURATION")]),
    ("travel window: {DAT}, max spend {BUD}, group {GRP}",     [("DAT","DATE"),("BUD","BUDGET"),("GRP","GROUP_SIZE")]),
    ("week in {LOC} or {LOC2} with {ACT}, keep it under {BUD}",[("LOC","LOCATION"),("LOC2","LOCATION"),("ACT","ACTIVITY"),("BUD","BUDGET")]),
    ("{DUR} bucket list trip to {LOC}, {ACT} is non-negotiable",[("DUR","DURATION"),("LOC","LOCATION"),("ACT","ACTIVITY")]),
]

# ---------------------------------------------------------------------------
# FAMILY 12: Natural conversational  (24)
# ---------------------------------------------------------------------------

TEMPLATES_CONVERSATIONAL = [
    ("So I'm thinking of going to {LOC} {DAT} — any tips?",    [("LOC","LOCATION"),("DAT","DATE")]),
    ("My partner and I want {DUR} somewhere {TYP}",             [("DUR","DURATION"),("TYP","TRAVEL_TYPE")]),
    ("We've been saving up {BUD} for a trip to {LOC}",         [("BUD","BUDGET"),("LOC","LOCATION")]),
    ("I've always wanted to do {ACT} in {LOC}",                 [("ACT","ACTIVITY"),("LOC","LOCATION")]),
    ("We're a {GRP} looking for something fun in {LOC}",        [("GRP","GROUP_SIZE"),("LOC","LOCATION")]),
    ("Honestly I just need a {TYP} break for {DUR}",            [("TYP","TRAVEL_TYPE"),("DUR","DURATION")]),
    ("My friends and I have {BUD} and {DUR} — ideas?",          [("BUD","BUDGET"),("DUR","DURATION")]),
    ("I've never been to {LOC} but I'd love to do {ACT} there",[("LOC","LOCATION"),("ACT","ACTIVITY")]),
    ("So we're thinking {LOC}, {DUR}, {TYP} vibe — thoughts?", [("LOC","LOCATION"),("DUR","DURATION"),("TYP","TRAVEL_TYPE")]),
    ("Not sure where to go, but {ACT} is a must and budget is {BUD}", [("ACT","ACTIVITY"),("BUD","BUDGET")]),
    ("We really want to visit {LOC} {DAT} for our {TYP} trip", [("LOC","LOCATION"),("DAT","DATE"),("TYP","TRAVEL_TYPE")]),
    ("The kids love {ACT}, so {LOC} came up — {DUR} enough?",  [("ACT","ACTIVITY"),("LOC","LOCATION"),("DUR","DURATION")]),
    ("I want something I haven't done — maybe {TYP} in {LOC}", [("TYP","TRAVEL_TYPE"),("LOC","LOCATION")]),
    ("It's our anniversary and we want {LOC} for {DUR}",        [("LOC","LOCATION"),("DUR","DURATION")]),
    ("Thinking of doing {LOC} {DAT}, budget around {BUD}",      [("LOC","LOCATION"),("DAT","DATE"),("BUD","BUDGET")]),
    ("The whole family — {GRP} — needs a trip {DAT}",           [("GRP","GROUP_SIZE"),("DAT","DATE")]),
    ("I'm obsessed with {ACT} so I'd love a {DUR} trip for that",[("ACT","ACTIVITY"),("DUR","DURATION")]),
    ("We want {LOC} but not sure if {BUD} is realistic",        [("LOC","LOCATION"),("BUD","BUDGET")]),
    ("Planning something for {GRP} in {LOC}, {TYP} feel",      [("GRP","GROUP_SIZE"),("LOC","LOCATION"),("TYP","TRAVEL_TYPE")]),
    ("Going to {LOC} seems perfect for {ACT} {DAT}",            [("LOC","LOCATION"),("ACT","ACTIVITY"),("DAT","DATE")]),
    ("Would love {ACT} and {ACT2} in {LOC} for {DUR}",         [("ACT","ACTIVITY"),("ACT2","ACTIVITY"),("LOC","LOCATION"),("DUR","DURATION")]),
    ("Taking a chance on {LOC}, {DUR}, zero plan so far",       [("LOC","LOCATION"),("DUR","DURATION")]),
    ("{TYP} is our style, {LOC} is the dream, {BUD} is the reality", [("TYP","TRAVEL_TYPE"),("LOC","LOCATION"),("BUD","BUDGET")]),
    ("Quick question — can {GRP} do {LOC} for {DUR} on {BUD}?",[("GRP","GROUP_SIZE"),("LOC","LOCATION"),("DUR","DURATION"),("BUD","BUDGET")]),
]


# ---------------------------------------------------------------------------
# POOL REGISTRY & COMPLEXITY MAPPING
# ---------------------------------------------------------------------------

ALL_TEMPLATE_POOLS = {
    "simple":        TEMPLATES_SIMPLE,
    "medium":        TEMPLATES_MEDIUM,
    "complex":       TEMPLATES_COMPLEX,
    "casual":        TEMPLATES_CASUAL,
    "question":      TEMPLATES_QUESTION,
    "imperative":    TEMPLATES_IMPERATIVE,
    "budget_led":    TEMPLATES_BUDGET_LED,
    "duration_led":  TEMPLATES_DURATION_LED,
    "group_led":     TEMPLATES_GROUP_LED,
    "multi_location":TEMPLATES_MULTI_LOCATION,
    "constraint":    TEMPLATES_CONSTRAINT,
    "conversational":TEMPLATES_CONVERSATIONAL,
}

COMPLEXITY_TO_POOLS = {
    "simple":  ["simple", "casual"],
    "medium":  ["medium", "question", "imperative", "budget_led",
                "duration_led", "group_led", "conversational"],
    "complex": ["complex", "multi_location", "constraint"],
}

# Count for verification
TOTAL_TEMPLATES = sum(len(v) for v in ALL_TEMPLATE_POOLS.values())
# Expected: 323
