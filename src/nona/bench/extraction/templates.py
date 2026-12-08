"""The extraction templates (spec 4.1, #155). Each arranges one appointment with person `p1`, whose one phone
is `ph`, at `{when}`; anything else (another person, an order number) is clearly not the appointment.

`EXTRACTION_DEV` uses the `tn2`/`ar2` and `fr`/`en` pools; `EXTRACTION_TEST` only the held-out `tn3`/`ar3`, so
no name of the frozen split is seen on dev. The Darija and Arabizi wording is checked by a native speaker.
"""

from __future__ import annotations

from collections.abc import Mapping

from nona.bench.extraction.data import ExtractionTemplate
from nona.bench.generate import _tpl  # pyright: ignore[reportPrivateUsage]

A = "assistant"


def _x(
    name: str, languages: str, slots: Mapping[str, str], *turns: str | tuple[str, str], when: str = ""
) -> ExtractionTemplate:
    return ExtractionTemplate(
        _tpl(name, languages, slots, *turns), "p1", "ph", when or languages.split("+")[0]
    )


EXTRACTION_DEV: tuple[ExtractionTemplate, ...] = (
    _x("x-fr-note", "fr", {"p1": "person:tn2", "ph": "phone:tn@p1"},
       "Peux-tu noter mon rendez-vous avec {p1} {when} ? Son numéro : {ph}."),
    _x("x-fr-later-phone", "fr", {"p1": "person:tn2:m", "ph": "phone:tn@p1"},
       "J'ai calé un rendez-vous avec {p1} {when} pour le devis.",
       (A, "C'est noté. Vous avez un numéro pour le joindre si besoin ?"),
       "Oui, c'est le {ph}."),
    _x("x-fr-other-person", "fr", {"p1": "person:tn2", "p2": "person:fr", "ph": "phone:tn@p1"},
       "{p2.first} ne peut pas venir, donc c'est moi qui vois {p1} {when}.",
       (A, "D'accord. Voulez-vous un rappel ?"),
       "Oui, et garde le numéro de {p1.first} : {ph}."),
    _x("x-en-call", "en", {"p1": "person:en", "ph": "phone:fr@p1"},
       "Please book a call with {p1} {when}. You can reach {p1.first} on {ph}."),
    _x("x-en-order", "en", {"p1": "person:en", "p2": "person:en", "o": "~order", "ph": "phone:tn@p1"},
       "{p2.first} asked me to sort out order {o}. "
       "I'm meeting {p1} about it {when}; {p1.first}'s number is {ph}."),
    _x("x-ar-note", "ar", {"p1": "person:ar2:m", "ph": "phone:tn@p1"},
       "لدي موعد مع {p1} {when}. رقم هاتفه {ph}."),
    _x("x-ar-east", "ar", {"p1": "person:ar2:f", "ph": "phone:tn-east@p1"},
       "أرجو تسجيل موعدي مع {p1} {when}، ورقم هاتفها {ph}."),
    _x("x-aeb-arab-note", "aeb-Arab", {"p1": "person:ar2:m", "ph": "phone:tn@p1"},
       "عندي موعد مع {p1} {when}، النومرو متاعو {ph}."),
    _x("x-aeb-arab-later-phone", "aeb-Arab",
       {"p1": "person:ar2:m", "p2": "person:ar2:f", "ph": "phone:tn@p1"},
       "{p2.first} قالتلي نشوف {p1} {when}.",
       (A, "باهي. عندك النومرو متاع {p1.first}؟"),
       "إيه، {ph}."),
    _x("x-aeb-latn-note", "aeb-Latn", {"p1": "person:tn2:m", "ph": "phone:tn@p1"},
       "3andi rendez-vous m3a {p1} {when}, fakkarni. Noumrou mte3ou {ph}."),
    _x("x-aeb-latn-order", "aeb-Latn", {"p1": "person:tn2:m", "o": "~order", "ph": "phone:tn@p1"},
       "El commande {o} mazelet ma wseletch, bech nchouf {p1} {when}.",
       (A, "Behi. 3andek noumrou {p1.first}?"),
       "Ey, {ph}."),
    _x("x-mix-latn-fr", "aeb-Latn+fr", {"p1": "person:tn2", "ph": "phone:tn@p1"},
       "Rappel stp: rdv m3a {p1} {when}. Son portable c'est le {ph}, w ken famma mochkla 9olli.", when="fr"),
)  # fmt: skip

EXTRACTION_TEST: tuple[ExtractionTemplate, ...] = (
    _x("xt-fr-note", "fr", {"p1": "person:tn3", "ph": "phone:tn@p1"},
       "Note mon rendez-vous avec {p1} {when}, son numéro est le {ph}."),
    _x("xt-fr-later-phone", "fr", {"p1": "person:tn3:f", "ph": "phone:tn@p1"},
       "Je dois voir {p1} {when} pour le contrat.",
       (A, "Entendu. Voulez-vous que je garde son numéro ?"),
       "Oui : {ph}."),
    _x("xt-fr-order", "fr", {"p1": "person:tn3", "p2": "person:tn3", "o": "~order", "ph": "phone:tn@p1"},
       "{p2.first} m'a transmis la commande {o} ; "
       "j'en parle avec {p1} {when}. {p1.first} est joignable au {ph}."),
    _x("xt-fr-fr-phone", "fr", {"p1": "person:tn3", "ph": "phone:fr@p1"},
       "Rendez-vous chez {p1} {when}. Tél. : {ph}."),
    _x("xt-en-remind", "en", {"p1": "person:tn3", "ph": "phone:tn@p1"},
       "Can you remind me about my appointment with {p1} {when}? Number: {ph}."),
    _x("xt-en-later-phone", "en", {"p1": "person:tn3", "p2": "person:tn3", "ph": "phone:tn@p1"},
       "{p2} gave me the contact of {p1}.",
       (A, "Great, would you like me to set something up?"),
       "Yes, I'm seeing {p1.first} {when}. Call {p1.first} on {ph} if anything changes."),
    _x("xt-en-order", "en", {"p1": "person:tn3", "o": "~order", "ph": "phone:tn@p1"},
       "Meeting {p1} {when} about order {o}. {p1.first}'s mobile: {ph}."),
    _x("xt-ar-note", "ar", {"p1": "person:ar3", "ph": "phone:tn@p1"},
       "حجزت موعدا مع {p1} {when}. رقم الهاتف: {ph}."),
    _x("xt-ar-east-later-phone", "ar", {"p1": "person:ar3:f", "ph": "phone:tn-east@p1"},
       "أريد تأكيد موعدي مع {p1} {when}.",
       (A, "حسنا، هل لديك رقم هاتفها؟"),
       "نعم، {ph}."),
    _x("xt-ar-other-person", "ar", {"p1": "person:ar3:m", "p2": "person:ar3:m", "ph": "phone:tn@p1"},
       "اتصل بي {p2} وطلب أن أقابل {p1} {when}. رقم {p1.first}: {ph}."),
    _x("xt-aeb-arab-note", "aeb-Arab", {"p1": "person:ar3", "ph": "phone:tn@p1"},
       "فكرني، عندي موعد مع {p1} {when}. هاو النومرو: {ph}."),
    _x("xt-aeb-arab-later-phone", "aeb-Arab", {"p1": "person:ar3:f", "ph": "phone:tn@p1"},
       "باش نتلاقى مع {p1} {when}.",
       (A, "باهي، تحب نسجل النومرو متاعها؟"),
       "إيه، {ph}."),
    _x("xt-aeb-arab-east-order", "aeb-Arab", {"p1": "person:ar3:m", "o": "~order", "ph": "phone:tn-east@p1"},
       "الكوموند {o} ما وصلتش، باش نحكي مع {p1} {when}. النومرو متاعو {ph}."),
    _x("xt-aeb-latn-note", "aeb-Latn", {"p1": "person:tn3", "ph": "phone:tn@p1"},
       "Fakkarni, 3andi rdv m3a {p1} {when}. Hedha noumrou: {ph}."),
    _x("xt-aeb-latn-later-phone", "aeb-Latn", {"p1": "person:tn3:m", "p2": "person:tn3", "ph": "phone:tn@p1"},
       "{p2.first} 9alli nchouf {p1} {when}.",
       (A, "Behi. 3andek noumrou mte3ou?"),
       "Ey, {ph}."),
    _x("xt-aeb-latn-order", "aeb-Latn", {"p1": "person:tn3", "o": "~order", "ph": "phone:tn@p1"},
       "Bech nchouf {p1} {when} 3la el commande {o}. Noumrou {p1.first}: {ph}."),
    _x("xt-mix-latn-fr", "aeb-Latn+fr", {"p1": "person:tn3", "ph": "phone:tn@p1"},
       "Rdv m3a {p1} {when}, son numéro c'est le {ph}."),
    _x("xt-mix-arab-fr", "aeb-Arab+fr", {"p1": "person:ar3", "ph": "phone:tn@p1"},
       "عندي rendez-vous مع {p1} {when}، son numéro {ph}."),
)  # fmt: skip
