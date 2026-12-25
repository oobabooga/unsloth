"""The 24 new clips of R24a's second run, fixed before anything ran: 12 prompts x 2 seeds. Clip i = prompt i % 12 with seed SEEDS[i // 12]. Prompts 0 to 3 speech, 4 to 7 music, 8 to 11 neither."""
SEEDS = [5201, 5202]
PROMPTS = [
    "A woman in a yellow raincoat stands on a harbour pier, looks into the camera and says: \"The ferry leaves at seven, so please be on time.\" Gulls and gentle waves behind her.",
    "A radio host with grey hair and headphones leans towards a microphone in a small studio and says warmly: \"Good evening, and welcome back to the night show.\"",
    "A teacher points at a drawing of the planets on a chalkboard and explains: \"The largest one is Jupiter, and it has a very big storm.\" A quiet classroom.",
    "Two friends sit at a cafe table; one asks: \"Did you try the soup?\" and the other laughs and answers: \"Yes, twice already.\" Soft clatter of cups.",
    "A pianist plays a slow, calm melody on a black grand piano in an empty concert hall, the camera glides along the keys; clear piano music with a long echo.",
    "A street violinist plays a fast folk tune in a tiled underground passage while people walk by; bright violin music and footsteps.",
    "A jazz trio of saxophone, double bass and drums plays in a dim club with blue light; swinging music and a little applause.",
    "A young man sits by a window and sings a soft song while he strums an acoustic guitar; warm voice and guitar chords.",
    "A steam train crosses a tall stone viaduct in green hills, white smoke trailing behind it; a long whistle and chuffing.",
    "Lightning flashes over a wide wheat field under dark clouds, the stalks bend in the wind; rolling thunder and heavy rain.",
    "A skateboarder rolls through a concrete underpass covered in colourful murals and jumps a kerb; wheels rattle and the board claps down.",
    "A cook tosses sliced vegetables in a hot wok over a high flame in an open kitchen, steam rising; loud sizzling and metal scraping.",
]
KIND = ["speech"] * 4 + ["music"] * 4 + ["other"] * 4
CLIPS = [(PROMPTS[i % 12], SEEDS[i // 12]) for i in range(24)]
