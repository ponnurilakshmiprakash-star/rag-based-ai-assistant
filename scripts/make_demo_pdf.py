"""Create the original sample PDF used to try Asuna.

Usage:
    python scripts/make_demo_pdf.py
Writes sample_docs/the-quiet-hours.pdf (4 pages, selectable text).
Requires: reportlab
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "sample_docs" / "the-quiet-hours.pdf"

INK = HexColor("#1b2733")
RUST = HexColor("#b8431f")
MUTED = HexColor("#6f6a60")

TITLE = "The Quiet Hours"
KICKER = "A FIELD GUIDE TO SLEEP, LIGHT, AND ATTENTION"


def styles():
    base = getSampleStyleSheet()
    return {
        "kicker": ParagraphStyle(
            "Kicker", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8.5,
            leading=11, textColor=RUST, spaceAfter=10,
        ),
        "title": ParagraphStyle(
            "Title", parent=base["Title"], fontName="Helvetica-Bold", fontSize=32,
            leading=35, textColor=INK, alignment=0, spaceAfter=8,
        ),
        "subtitle": ParagraphStyle(
            "Subtitle", parent=base["Normal"], fontName="Helvetica-Oblique", fontSize=13,
            leading=18, textColor=MUTED, spaceAfter=18,
        ),
        "h2": ParagraphStyle(
            "H2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=15,
            leading=19, textColor=INK, spaceBefore=14, spaceAfter=6,
        ),
        "body": ParagraphStyle(
            "Body", parent=base["BodyText"], fontName="Helvetica", fontSize=10.2,
            leading=15.2, textColor=INK, spaceAfter=7,
        ),
        "bullet": ParagraphStyle(
            "Bullet", parent=base["BodyText"], fontName="Helvetica", fontSize=10.2,
            leading=15.0, textColor=INK, leftIndent=13, bulletIndent=2, spaceAfter=4.5,
        ),
        "quote": ParagraphStyle(
            "Quote", parent=base["BodyText"], fontName="Helvetica-Oblique", fontSize=12.5,
            leading=17.5, textColor=RUST, leftIndent=12, rightIndent=12,
            spaceBefore=10, spaceAfter=12,
        ),
        "small": ParagraphStyle(
            "Small", parent=base["BodyText"], fontName="Helvetica", fontSize=8.5,
            leading=12, textColor=MUTED, spaceBefore=8,
        ),
    }


S = styles()


def bullet(text: str) -> Paragraph:
    return Paragraph(text, S["bullet"], bulletText="•")


def footer(canvas, doc):
    canvas.saveState()
    width, _ = A4
    canvas.setStrokeColor(HexColor("#d9d0c0"))
    canvas.setLineWidth(0.6)
    canvas.line(22 * mm, 16 * mm, width - 22 * mm, 16 * mm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    if doc.page > 1:
        canvas.drawString(22 * mm, 22 * mm, "The Quiet Hours · Field Guide")
    canvas.drawRightString(width - 22 * mm, 22 * mm, str(doc.page))
    canvas.restoreState()


def build():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        leftMargin=22 * mm,
        rightMargin=22 * mm,
        topMargin=22 * mm,
        bottomMargin=25 * mm,
        title="The Quiet Hours: A Field Guide to Sleep, Light, and Attention",
        author="Asuna demo library",
        subject="Sleep, circadian rhythm, and attention",
    )

    story = []

    # ---------------------------------------------------------------- page 1
    story.append(Paragraph(KICKER, S["kicker"]))
    story.append(Paragraph(TITLE, S["title"]))
    story.append(Paragraph("A practical, evidence-informed guide to the hours that shape your day.", S["subtitle"]))
    story.append(Paragraph(
        "Most people treat sleep as the leftover part of the day: whatever remains after work, "
        "messages, and one more episode. This guide takes the opposite view. Sleep is an active "
        "process that restores attention, stabilises mood, and consolidates what you learned. "
        "The pages that follow explain how a night of sleep works, how light and caffeine move "
        "your internal clock, and how to design an evening that makes tomorrow easier.",
        S["body"],
    ))

    story.append(Paragraph("Why sleep is a performance tool", S["h2"]))
    story.append(bullet(
        "<b>Duration.</b> Most healthy adults need between 7 and 9 hours of sleep per night. "
        "A small share of people genuinely thrive on less, but most people who claim to need "
        "six hours are simply used to the feeling."
    ))
    story.append(bullet(
        "<b>Attention.</b> After roughly 17 to 19 hours awake, reaction time and error rates "
        "resemble those of people with a blood alcohol concentration near the legal driving limit. "
        "People are poor at noticing this decline in themselves."
    ))
    story.append(bullet(
        "<b>Debt.</b> Short sleep accumulates across days. A single long weekend lie-in improves "
        "mood but does not fully repay a week of six-hour nights, and it can shift your body clock "
        "later, making Monday morning harder."
    ))
    story.append(Paragraph(
        "&ldquo;Sleep is not the opposite of work. It is the maintenance window that makes good work possible.&rdquo;",
        S["quote"],
    ))

    story.append(Paragraph("What happens across a night", S["h2"]))
    story.append(Paragraph(
        "Sleep is not one uniform state. The brain cycles through lighter sleep, deep slow-wave "
        "sleep, and rapid eye movement (REM) sleep in repeating blocks. A full cycle lasts about "
        "90 to 110 minutes, and a typical night contains four to six cycles. Deep sleep is most "
        "abundant in the first half of the night, while REM sleep grows longer toward morning. "
        "That is why cutting a night short by an hour or two removes a disproportionate share "
        "of REM sleep.",
        S["body"],
    ))
    story.append(Paragraph(
        "Slow-wave sleep supports physical repair, immune function, and the transfer of facts "
        "into long-term memory. REM sleep is busy with emotional processing, pattern recognition, "
        "and creative problem solving. Both stages matter, which is why consistent timing across "
        "the whole night is more valuable than a few perfect hours.",
        S["body"],
    ))
    story.append(Paragraph(
        "The guide treats sleep as a system with three levers: timing, light, and arousal. "
        "Timing is when you sleep and wake. Light tells the clock what time it is. Arousal covers "
        "caffeine, alcohol, stress, temperature, and stimulation close to bedtime.",
        S["body"],
    ))
    story.append(PageBreak())

    # ---------------------------------------------------------------- page 2
    story.append(Paragraph("Light is the master clock", S["h2"]))
    story.append(Paragraph(
        "Deep in the brain, a small cluster of neurons called the suprachiasmatic nucleus keeps "
        "a daily rhythm of roughly 24 hours. Morning light resets that clock each day. Outdoor "
        "morning light can be 10,000 lux or more even under cloud cover, while ordinary indoor "
        "lighting is often only 200 to 500 lux. A short walk outside is therefore far more "
        "powerful than a bright lamp at your desk.",
        S["body"],
    ))
    story.append(bullet(
        "<b>Morning anchor.</b> Get 10 to 20 minutes of outdoor light within an hour of waking. "
        "Skip sunglasses; do not stare at the sun. This pulls your clock earlier and makes "
        "falling asleep that evening easier."
    ))
    story.append(bullet(
        "<b>Evening dimming.</b> In the two to three hours before bed, lower the lights, switch "
        "to warm lamps, and reduce bright overhead light. The goal is contrast: a bright morning "
        "and a dim evening send a clear signal."
    ))
    story.append(bullet(
        "<b>Teenagers and night owls.</b> Biological sleep timing naturally shifts later during "
        "adolescence, often by one to two hours. Forcing an early bedtime without changing light "
        "exposure can create a permanent state of jet lag."
    ))

    story.append(Paragraph("Caffeine, alcohol, and late meals", S["h2"]))
    story.append(Paragraph(
        "Caffeine blocks adenosine, the molecule that builds sleep pressure during the day. Its "
        "half-life in most adults is about 5 to 6 hours, meaning half the caffeine from a 2 p.m. "
        "coffee is still circulating around 8 p.m. A reasonable rule is to stop caffeine 8 to 10 "
        "hours before bed. Energy drinks and some teas count. Because sensitivity varies widely, "
        "a person who falls asleep easily after an evening espresso may still lose deep sleep "
        "without noticing.",
        S["body"],
    ))
    story.append(bullet(
        "<b>Alcohol.</b> A drink can make you feel drowsy, but as it is metabolised it fragments "
        "the second half of the night and suppresses REM sleep. It also relaxes the muscles of the "
        "airway, which can worsen snoring."
    ))
    story.append(bullet(
        "<b>Late meals.</b> Heavy meals within two hours of bedtime can cause reflux and raise "
        "core temperature, both of which delay sleep onset. A light snack is fine for most people."
    ))
    story.append(bullet(
        "<b>Nicotine.</b> Nicotine is a stimulant. Smokers tend to sleep more lightly and wake "
        "more often, even when they do not notice it."
    ))
    story.append(Paragraph("The 10-3-2-1 rule", S["h2"]))
    story.append(Paragraph(
        "A simple memory aid captures the timing of evening inputs: no caffeine for 10 hours "
        "before bed, no food or alcohol for 3 hours before, no work for 2 hours before, and no "
        "screens for 1 hour before. Treat the numbers as guide rails rather than laws. The "
        "sequence matters more than perfection: caffeine is the earliest cut-off, screens and "
        "work the latest.",
        S["body"],
    ))
    story.append(PageBreak())

    # ---------------------------------------------------------------- page 3
    story.append(Paragraph("Build an evening landing strip", S["h2"]))
    story.append(Paragraph(
        "Pilots do not drop an aircraft onto the runway from cruising altitude. They descend "
        "gradually. Sleep works the same way. A landing strip is a repeatable 45-minute sequence "
        "that lowers arousal before lights-out. Pair it with a fixed wake time, which anchors the "
        "body clock more reliably than a fixed bedtime.",
        S["body"],
    ))
    story.append(bullet(
        "<b>Cool the room.</b> A bedroom around 18 to 20 degrees Celsius (65 to 68 degrees "
        "Fahrenheit) supports the natural drop in core temperature that accompanies sleep."
    ))
    story.append(bullet(
        "<b>Keep it dark and quiet.</b> Use blackout curtains or an eye mask, and consider earplugs "
        "if your street is noisy. Darkness supports melatonin release."
    ))
    story.append(bullet(
        "<b>Create a boring ritual.</b> Stretch, shower, read paper pages, or listen to a quiet "
        "podcast at low volume. The same sequence each night becomes a cue that sleep is next."
    ))
    story.append(bullet(
        "<b>Use the 20-minute rule.</b> If you are awake and frustrated for more than about 20 "
        "minutes, get up, keep the lights dim, and do something dull until sleepiness returns. "
        "This protects the bed from becoming a place of worry."
    ))

    story.append(Paragraph("Naps and shift work", S["h2"]))
    story.append(Paragraph(
        "Naps can restore alertness, but timing decides whether they help or hurt. A short nap "
        "of 10 to 20 minutes, taken before mid-afternoon, reduces sleep pressure only slightly "
        "and leaves you refreshed. A nap of 30 to 60 minutes can leave you groggy because you "
        "wake from deep sleep. A full 90-minute nap lets you complete a cycle and is useful after "
        "a poor night, provided it finishes early enough to protect evening sleep. Some people "
        "combine a cup of coffee with a 20-minute nap: caffeine peaks as they wake, a strategy "
        "known as a caffeine nap.",
        S["body"],
    ))
    story.append(Paragraph(
        "Shift workers face a different problem. The strategy called anchor sleep sets aside a "
        "consistent 3 to 4 hour block of sleep at the same time every day, even if other sleep is "
        "split. Add strategic caffeine at the start of the shift, bright light during the early "
        "hours, and sunglasses on the commute home so morning sun does not wake the clock too soon.",
        S["body"],
    ))

    story.append(Paragraph("Measure without obsessing", S["h2"]))
    story.append(Paragraph(
        "Consumer wearables estimate sleep from movement and heart rate; they are reasonably good "
        "at showing your usual timing and duration, but they cannot reliably identify sleep stages "
        "or diagnose disorders. Use trends across several weeks, not a single nightly score. If "
        "you want to track improvement, a simple paper diary recording bedtime, wake time, and "
        "how rested you feel is a strong start.",
        S["body"],
    ))
    story.append(Paragraph(
        "Talk to a clinician if you snore loudly and gasp at night, fall asleep while driving, "
        "feel sleepy despite seven or more hours in bed, or have had trouble sleeping for more "
        "than three nights a week for three weeks or longer. Cognitive behavioural therapy for "
        "insomnia (CBT-I) is the first-line treatment and is more effective than sleeping pills "
        "over the long term.",
        S["body"],
    ))
    story.append(PageBreak())

    # ---------------------------------------------------------------- page 4
    story.append(Paragraph("A seven-day reset", S["h2"]))
    story.append(Paragraph(
        "Change one habit at a time so you can tell what is working. Keep the plan for a full week "
        "before adding anything else. If you miss a day, resume the next morning with a normal "
        "wake time; do not try to repay the gap.",
        S["body"],
    ))
    story.append(bullet("<b>Day 1 — Anchor the wake time.</b> Pick a wake time you can keep seven days a week, including the weekend, and set it within a one-hour window."))
    story.append(bullet("<b>Day 2 — Add morning light.</b> Go outside for 10 to 20 minutes within an hour of waking."))
    story.append(bullet("<b>Day 3 — Set a caffeine curfew.</b> Stop caffeine 8 to 10 hours before bedtime; switch to water, herbal tea, or decaf."))
    story.append(bullet("<b>Day 4 — Design a 45-minute landing strip.</b> Choose three calming actions and do them in the same order."))
    story.append(bullet("<b>Day 5 — Cool and darken the bedroom.</b> Aim for 18 to 20 degrees Celsius and remove or cover the brightest light source."))
    story.append(bullet("<b>Day 6 — Start a screen curfew.</b> Put phones and laptops out of reach for the last hour before bed and charge them outside the bedroom if you can."))
    story.append(bullet("<b>Day 7 — Review and keep two.</b> Note which changes felt easiest and most useful. Keep the two that helped and repeat the cycle if you want to add more."))

    story.append(Paragraph("Frequently asked questions", S["h2"]))
    story.append(Paragraph(
        "<b>Is six hours enough?</b> Most adults need 7 to 9 hours. Consistently sleeping six hours "
        "impairs attention and learning even when you feel fine. If you wake naturally after six "
        "hours and feel alert all day without caffeine, you may be in the small group that needs "
        "less, or you may be borrowing against a debt that shows up later.",
        S["body"],
    ))
    story.append(Paragraph(
        "<b>Does melatonin help?</b> Melatonin can shift the timing of sleep and modestly shorten "
        "the time it takes to fall asleep. It is not a sleeping pill and it does not fix poor "
        "sleep habits. Ask a clinician or pharmacist about timing and dose, especially if you take "
        "other medicines.",
        S["body"],
    ))
    story.append(Paragraph(
        "<b>Should I exercise in the evening?</b> Regular exercise improves sleep quality. For "
        "some people, vigorous exercise within one to two hours of bed delays sleep; if that "
        "happens, move the session earlier or choose gentler activity such as walking or stretching.",
        S["body"],
    ))
    story.append(Paragraph(
        "<b>Can I catch up at the weekend?</b> Sleeping in by more than about one hour shifts your "
        "body clock later and makes Monday harder. A short nap or a modest lie-in of up to one "
        "hour is usually gentler than a long catch-up sleep.",
        S["body"],
    ))
    story.append(Paragraph(
        "<b>What is the single most useful change?</b> Keep a consistent wake time and get morning "
        "light. Those two habits stabilise the clock, and a stable clock makes every other habit "
        "easier to keep.",
        S["body"],
    ))
    story.append(Spacer(1, 14))
    story.append(Paragraph("Attention is built the night before. Start with one quiet hour.", S["quote"]))
    story.append(Paragraph(
        "This is an original sample document written for the Asuna demo library. It is "
        "general information, not medical advice.",
        S["small"],
    ))

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Wrote {OUTPUT} ({OUTPUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build()
