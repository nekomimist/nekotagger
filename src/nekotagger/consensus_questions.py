"""Fixed visual questions and their tag vocabularies for consensus review."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Question:
    prompt: str
    values: tuple[str, ...]


COLORS = "black white grey brown red orange yellow green aqua blue purple pink"
QUESTIONS: dict[str, Question] = {}
ATTRIBUTES: dict[str, tuple[str, str]] = {}


def _group(key: str, prompt: str, words: str, pattern: str = "{}") -> None:
    values = tuple(words.split())
    QUESTIONS[key] = Question(prompt, values)
    for value in values:
        ATTRIBUTES[pattern.format(value)] = (key, value)


_group(
    "mouth",
    "What is the state of each visible mouth? A visible gap counts as open.",
    "open closed",
    "{}_mouth",
)
_group(
    "hair_length",
    "Where do the longest strands end? Short ends around the chin or above, medium near "
    "the shoulders, long extends well below the shoulders. If the end is hidden use "
    "unclear.",
    "short medium long",
    "{}_hair",
)
_group(
    "hair_color",
    "What primary colors are visible in the hair? Ignore shading.",
    COLORS + " blonde",
    "{}_hair",
)
_group(
    "eye_color",
    "What colors are the visible irises? Ignore highlights.",
    COLORS,
    "{}_eyes",
)
_group(
    "pose",
    "What is each person's body position or movement?",
    "standing sitting squatting kneeling lying walking running jumping",
)
_group(
    "setting",
    "Is the subject positioned inside a building or outside? A window view alone does not "
    "place the subject outside.",
    "indoors outdoors",
)
_group(
    "time",
    "What time of day is visibly depicted? Use unclear for a plain backdrop.",
    "day night twilight",
)
_group(
    "sleeves",
    "What are the actual sleeve lengths of visible garments?",
    "short_sleeves long_sleeves sleeveless",
)
_group(
    "garments",
    "List distinct garments clearly identifiable by their construction. Distinguish two- "
    "piece outfits from one-piece dresses. Ignore ambiguous hidden layers.",
    "shirt blouse jacket cardigan sweater hoodie dress skirt pants shorts coat vest "
    "overalls jumpsuit pajamas",
)
_group(
    "shoes",
    "Which kinds of footwear are visible? Bare feet without socks count as barefoot. "
    "Exclude hidden feet.",
    "shoes boots sandals sneakers loafers mary_janes slippers barefoot",
)
_group(
    "objects",
    "Identify clearly visible objects in the scene from the provided vocabulary. Omit "
    "anything only inferred.",
    "window door table chair bench teapot teacup bottle vase bouquet flower_pot "
    "potted_plant lamppost road_sign vending_machine refrigerator mirror clock book "
    "umbrella bag fence railing stairs tree bush flower",
)
_group(
    "texture",
    "How do the main hair strands bend? Distinguish repeated curls/ringlets from gentle "
    "waves; different sections may differ.",
    "straight_hair wavy_hair curly_hair",
)
_group(
    "hair_details",
    "Describe visible hair arrangements. Braided bangs are braided fringe on the forehead; "
    "a braid at the side of the head can be a side braid. One side up is one section tied "
    "on only one side.",
    "side_braid braided_bangs twin_braids french_braid crown_braid single_braid ponytail "
    "twintails one_side_up hair_bun",
)
_group(
    "accessories",
    "Which separate accessories are clearly visible? For jewelry select jewelry as well as "
    "any applicable subtype. A glint alone is insufficient.",
    "earrings necklace bracelet ring brooch jewelry belt suspenders glasses scarf hairclip ribbon",
)
_group(
    "construction",
    "Identify visible garment construction. A hood is attached to the garment; a detached "
    "hat is not a hood. For a compound garment type, confirm both the garment and its "
    "feature. Dolphin shorts have curved hems and side slits.",
    "hood collared_shirt collared_dress frilled_shirt frilled_dress frilled_skirt "
    "pleated_skirt pleated_dress dolphin_shorts pocket buttons zipper",
)
_group(
    "sleeve_shape",
    "What sleeve construction is visible? For puffed sleeves select puffy_sleeves and the "
    "exact length only if clear. For rolled sleeves look for turned-back fabric.",
    "puffy_sleeves puffy_short_sleeves puffy_long_sleeves frilled_sleeves "
    "sleeves_rolled_up wide_sleeves",
)
_group(
    "print",
    "Which motifs repeat in the clothing fabric? Distinguish fruit/food from flowers, "
    "animal faces from plain dots. Do not count decorations elsewhere in the scene.",
    "floral_print food_print animal_print polka_dot striped_clothes plaid star_print heart_print",
)

for item in (
    "shirt",
    "dress",
    "skirt",
    "shorts",
    "pants",
    "socks",
    "footwear",
    "bow",
    "jacket",
    "cardigan",
    "sweater",
    "hoodie",
    "pajamas",
    "flower",
):
    _group(
        item + "_colors",
        f"Which primary colors appear on visible {item} items? Use none when the item is absent. "
        "Ignore shadows, tiny trim and reflected light.",
        COLORS,
        "{}_" + item,
    )

BASE_COMPETING = {
    "mouth",
    "hair_length",
    "pose",
    "setting",
    "time",
    "sleeves",
    "hair_color",
    "eye_color",
} | {key for key in QUESTIONS if key.endswith("_colors")}
EXTRA_FIELDS = {"texture", "hair_details", "accessories", "construction", "sleeve_shape", "print"}
DETAIL_FIELDS = EXTRA_FIELDS | {"garments", "shoes", "objects"}
