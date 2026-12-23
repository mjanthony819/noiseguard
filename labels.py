GROUPS = {
 "machinery": ["chainsaw","hand_saw","engine","vacuum_cleaner","washing_machine"],
 "vehicles":  ["airplane","car_horn","helicopter","train"],
 "alarms":    ["siren","clock_alarm","church_bells","glass_breaking","fireworks"],
 "people":    ["breathing","coughing","crying_baby","laughing","sneezing","snoring","clapping","footsteps","drinking_sipping"],
 "nature":    ["rain","sea_waves","wind","thunderstorm","crickets","chirping_birds","insects","water_drops","pouring_water","crackling_fire","frog","crow","rooster","hen","dog","cat","pig","cow","sheep"],
 "other":     ["brushing_teeth","toilet_flush","keyboard_typing","mouse_click","door_wood_creaks","door_wood_knock","can_opening","clock_tick"],
}
CAT2GROUP = {c: g for g, cs in GROUPS.items() for c in cs}
CLASSES = list(GROUPS)
