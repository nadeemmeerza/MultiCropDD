"""
Disease Information Module for MultiCropDD (Phase 12).

Provides general agricultural descriptions, common symptoms, preventive practices,
and guidance on when to consult an agricultural expert for all supported
PlantVillage classes, in both English and Hindi.

Note: Does not prescribe pesticide dosages or chemical treatments.
AI predictions are not a substitute for professional agricultural diagnosis.
"""

from src.data_exploration import parse_class_label

# Condition-level knowledge base keyed by condition/disease keyword
CONDITION_KNOWLEDGE = {
    "healthy": {
        "en": {
            "description": "The leaf appears healthy with normal green coloration and no visible lesions or fungal growth.",
            "symptoms": "Uniform leaf color, intact surface, and absence of spots, blight, or curling.",
            "precautions": (
                "Continue regular watering, balanced soil nutrition, proper plant spacing, "
                "and periodic field monitoring to catch early stress."
            ),
            "expert": "Consult an agricultural extension officer if you notice sudden wilting, root issues, or insect activity not visible on this leaf.",
        },
        "hi": {
            "description": "पत्ती स्वस्थ दिखाई देती है, इसका रंग सामान्य हरा है और कोई दाग या फफूंद नहीं है।",
            "symptoms": "एक समान हरा रंग, साफ सतह, और धब्बों या मुड़ने के कोई लक्षण नहीं।",
            "precautions": "नियमित सिंचाई, संतुलित पोषण, उचित दूरी और समय-समय पर खेत की निगरानी जारी रखें।",
            "expert": "यदि पौधे में अचानक मुरझाना या जड़ की समस्या दिखे तो कृषि विशेषज्ञ से सलाह लें।",
        },
    },
    "Apple_scab": {
        "en": {
            "description": "A common fungal disease of apple trees caused by Venturia inaequalis that thrives in cool, wet spring weather.",
            "symptoms": "Olive-green to dark brown velvety spots on leaves; severely affected leaves may curl and drop early.",
            "precautions": "Remove and destroy fallen leaves after harvest, prune trees for good airflow, and choose scab-resistant varieties when planting.",
            "expert": "Consult a local horticulturist or agricultural extension officer if spots spread rapidly across young foliage or fruit.",
        },
        "hi": {
            "description": "सेब में फफूंद (Venturia inaequalis) से होने वाला एक सामान्य रोग जो ठंडे और नमी वाले मौसम में फैलता है।",
            "symptoms": "पत्तियों पर जैतून-हरे से गहरे भूरे मखमली धब्बे; गंभीर स्थिति में पत्तियाँ मुड़कर समय से पहले गिर सकती हैं।",
            "precautions": "कटाई के बाद गिरी हुई पत्तियाँ हटाएँ, हवा के प्रवाह के लिए छँटाई करें और रोग-प्रतिरोधी किस्में चुनें।",
            "expert": "यदि धब्बे नई पत्तियों या फलों पर तेजी से फैलें तो बागवानी या कृषि विशेषज्ञ से संपर्क करें।",
        },
    },
    "Black_rot": {
        "en": {
            "description": "A fungal disease affecting crops such as apple and grape, often overwintering in mummified fruit and dead bark.",
            "symptoms": "Purple-to-brown circular spots on leaves ('frogeye' appearance in apple) and dark lesions on stems or fruit.",
            "precautions": "Prune dead wood, remove mummified fruits from the orchard or vineyard, and maintain good air circulation.",
            "expert": "Consult an agricultural expert before choosing an orchard or vineyard management plan if multiple branches show cankers.",
        },
        "hi": {
            "description": "सेब और अंगूर जैसी फसलों को प्रभावित करने वाला फफूंद रोग जो सूखे फलों और मृत छाल में जीवित रहता है।",
            "symptoms": "पत्तियों पर बैंगनी से भूरे गोल धब्बे और तने या फलों पर काले घाव।",
            "precautions": "सूखी टहनियों की छँटाई करें, पुराने सड़े फल हटाएँ और पौधों के बीच हवा का अच्छा प्रवाह बनाए रखें।",
            "expert": "यदि कई शाखाओं पर घाव दिखें तो उचित प्रबंधन हेतु कृषि विशेषज्ञ से सलाह लें।",
        },
    },
    "Cedar_apple_rust": {
        "en": {
            "description": "A fungal disease requiring both apple (or crabapple) and cedar/juniper hosts to complete its life cycle.",
            "symptoms": "Bright yellow-orange spots on the upper leaf surface that may develop tiny dark specks.",
            "precautions": "Avoid planting apple trees near wild cedar/juniper trees where possible, prune galls on nearby cedars, and plant resistant cultivars.",
            "expert": "Consult a local extension specialist if defoliation threatens tree vigor.",
        },
        "hi": {
            "description": "एक फफूंद रोग जिसे अपना जीवन चक्र पूरा करने के लिए सेब और देवदार/जूनिपर दोनों पौधों की आवश्यकता होती है।",
            "symptoms": "पत्ती की ऊपरी सतह पर चमकदार पीले-नारंगी धब्बे।",
            "precautions": "रोग-प्रतिरोधी किस्में लगाएँ और आसपास के संक्रमित पौधों की छँटाई करें।",
            "expert": "यदि पत्तियाँ अधिक झड़ने लगें तो कृषि विज्ञान केंद्र के विशेषज्ञ से सलाह लें।",
        },
    },
    "Powdery_mildew": {
        "en": {
            "description": "A widespread fungal infection caused by powdery mildew fungi that favours warm days, cool nights, and high humidity.",
            "symptoms": "White or greyish powdery coating on leaf surfaces, sometimes causing leaf curling or stunted shoots.",
            "precautions": "Ensure good sunlight and air circulation, avoid overhead watering late in the day, and remove heavily infected leaves.",
            "expert": "Seek advice from an agricultural officer if the white coating covers most new growth.",
        },
        "hi": {
            "description": "फफूंद से होने वाला रोग जो अधिक नमी और छायादार स्थानों में तेजी से फैलता है।",
            "symptoms": "पत्तियों की सतह पर सफेद या हल्के भूरे रंग का पाउडर जैसा आवरण।",
            "precautions": "पौधों को पर्याप्त धूप और हवा दें, ऊपर से सिंचाई से बचें और अधिक संक्रमित पत्तियाँ हटा दें।",
            "expert": "यदि नई कोपलों पर सफेद परत तेजी से फैले तो कृषि अधिकारी से परामर्श लें।",
        },
    },
    "Cercospora_leaf_spot": {
        "en": {
            "description": "Also known as Gray Leaf Spot in maize, this fungal disease thrives in warm, humid conditions and crop residue.",
            "symptoms": "Narrow, rectangular greyish-brown lesions bounded by leaf veins.",
            "precautions": "Practice crop rotation with non-host crops, plough under infected residue where appropriate, and use tolerant hybrids.",
            "expert": "Consult an agronomist if lesions merge and affect upper canopy leaves before grain fill.",
        },
        "hi": {
            "description": "मक्का में ग्रे लीफ स्पॉट के नाम से जाना जाने वाला फफूंद रोग जो गर्म और नम मौसम में फैलता है।",
            "symptoms": "पत्तियों की नसों के बीच संकरे, आयताकार भूरे-स्लेटी धब्बे।",
            "precautions": "फसल चक्र अपनाएँ, संक्रमित अवशेषों को नष्ट करें और सहनशील किस्मों का चयन करें।",
            "expert": "यदि ऊपरी पत्तियों पर धब्बे आपस में मिल रहे हों तो कृषि विशेषज्ञ से संपर्क करें।",
        },
    },
    "Common_rust": {
        "en": {
            "description": "A fungal disease of maize caused by Puccinia sorghi, spread by wind-borne spores.",
            "symptoms": "Small, elongated cinnamon-brown pustules scattered on both upper and lower leaf surfaces.",
            "precautions": "Plant resistant maize hybrids and monitor fields regularly during cool, humid weather.",
            "expert": "Consult a local extension officer if pustules cover a large portion of the leaf area early in the season.",
        },
        "hi": {
            "description": "हवा से फैलने वाले फफूंद (Puccinia sorghi) के कारण मक्का में होने वाला रतुआ रोग।",
            "symptoms": "पत्ती की दोनों सतहों पर छोटे, उभरे हुए दालचीनी-भूरे रंग के दाने।",
            "precautions": "रोग-प्रतिरोधी मक्का की किस्में उगाएँ और नम मौसम में खेत की नियमित निगरानी करें।",
            "expert": "यदि फसल की शुरुआती अवस्था में ही पत्तियाँ अधिक प्रभावित हों तो विशेषज्ञ की सलाह लें।",
        },
    },
    "Northern_Leaf_Blight": {
        "en": {
            "description": "A fungal foliar disease of maize caused by Exserohilum turcicum that reduces photosynthetic leaf area.",
            "symptoms": "Long, cigar-shaped greyish-green to tan lesions on leaves.",
            "precautions": "Use resistant hybrids, rotate crops, and manage infected crop residue after harvest.",
            "expert": "Contact an agronomist if blight reaches the ear leaf during silking.",
        },
        "hi": {
            "description": "मक्का में फफूंद (Exserohilum turcicum) से होने वाला झुलसा रोग जो प्रकाश संश्लेषण को कम करता है।",
            "symptoms": "पत्तियों पर लंबे, सिगार के आकार के भूरे-हरे धब्बे।",
            "precautions": "प्रतिरोधी संकर किस्में लगाएँ, फसल चक्र अपनाएँ और कटाई के बाद अवशेष प्रबंधन करें।",
            "expert": "यदि भुट्टे के पास की पत्तियाँ प्रभावित हों तो कृषि विशेषज्ञ से सलाह लें।",
        },
    },
    "Esca": {
        "en": {
            "description": "A complex grapevine trunk disease caused by multiple wood-inhabiting fungi.",
            "symptoms": "Interveinal yellowing or reddening ('tiger-stripe' pattern) on leaves and dark streaking inside wood.",
            "precautions": "Prune during dry weather, disinfect pruning tools between vines, and remove dead vines promptly.",
            "expert": "Consult a viticulture specialist for trunk-disease management and vineyard sanitation.",
        },
        "hi": {
            "description": "अंगूर की बेल के तने को प्रभावित करने वाला एक जटिल फफूंद रोग।",
            "symptoms": "पत्तियों की नसों के बीच पीलापन या लाल धारीदार ('टाइगर-स्ट्राइप') पैटर्न।",
            "precautions": "सूखे मौसम में छँटाई करें, छँटाई के औजारों को साफ रखें और मृत बेलों को हटा दें।",
            "expert": "बेलों के संरक्षण और प्रबंधन के लिए बागवानी विशेषज्ञ से सलाह लें।",
        },
    },
    "Leaf_blight": {
        "en": {
            "description": "A fungal leaf blight affecting grapevines late in the growing season.",
            "symptoms": "Irregular dark brown blotches with yellow margins that may merge and cause leaf drop.",
            "precautions": "Improve canopy airflow, remove fallen leaves, and avoid excessive overhead moisture.",
            "expert": "Consult a vineyard advisor if premature defoliation affects grape ripening.",
        },
        "hi": {
            "description": "अंगूर की पत्तियों को प्रभावित करने वाला फफूंद जनित झुलसा रोग।",
            "symptoms": "पत्तियों पर पीले किनारों वाले अनियमित गहरे भूरे धब्बे।",
            "precautions": "बेलों में हवा का प्रवाह बढ़ाएँ, गिरी हुई पत्तियाँ हटाएँ और अनावश्यक नमी से बचें।",
            "expert": "यदि फल पकने से पहले पत्तियाँ झड़ रही हों तो विशेषज्ञ से परामर्श लें।",
        },
    },
    "Haunglongbing": {
        "en": {
            "description": "Citrus Greening (Huanglongbing), a serious bacterial disease spread by citrus psyllid insects.",
            "symptoms": "Asymmetrical blotchy yellowing ('mottling') on leaves and small, misshapen, bitter fruit.",
            "precautions": "Use certified disease-free nursery stock, monitor for psyllid vectors, and remove confirmed infected trees to protect healthy orchards.",
            "expert": "Contact your regional agricultural or citrus department immediately, as Huanglongbing is a regulated quarantine concern in many areas.",
        },
        "hi": {
            "description": "सिट्रस ग्रीनिंग (Huanglongbing) नींबू/संतरे का एक गंभीर जीवाणु रोग है जो कीट (psyllid) से फैलता है।",
            "symptoms": "पत्तियों पर असमान पीले चकत्ते और छोटे, टेढ़े-मेढ़े व कड़वे फल।",
            "precautions": "प्रमाणित रोग-मुक्त पौधे लगाएँ, वाहक कीटों की निगरानी करें और संक्रमित पौधों को अलग करें।",
            "expert": "संदेह होने पर तुरंत नजदीकी कृषि विभाग या बागवानी अधिकारी से संपर्क करें।",
        },
    },
    "Bacterial_spot": {
        "en": {
            "description": "A bacterial disease affecting stone fruits, peppers, and tomatoes, spread by rain splash and contaminated tools.",
            "symptoms": "Small water-soaked spots that turn dark brown/black, sometimes surrounded by a yellow halo or leaving shot-holes.",
            "precautions": "Use disease-free seeds/transplants, avoid working in wet foliage, sanitise tools, and practice crop rotation.",
            "expert": "Consult an agricultural extension officer for region-specific bacterial disease management.",
        },
        "hi": {
            "description": "जीवाणु (बैक्टीरिया) से होने वाला रोग जो बारिश की छींटों और संक्रमित औजारों से फैलता है।",
            "symptoms": "पत्तियों पर छोटे पानी-भीगे धब्बे जो बाद में गहरे भूरे या काले हो जाते हैं और किनारे पीले हो सकते हैं।",
            "precautions": "रोग-मुक्त बीज/पौध उपयोग करें, गीले खेत में काम करने से बचें, औजार साफ रखें और फसल चक्र अपनाएँ।",
            "expert": "नियंत्रण के सही तरीकों के लिए कृषि विज्ञान केंद्र के विशेषज्ञ से सलाह लें।",
        },
    },
    "Early_blight": {
        "en": {
            "description": "A common fungal disease of potato and tomato caused by Alternaria solani.",
            "symptoms": "Dark brown spots with concentric rings ('target-board' pattern) usually starting on older lower leaves.",
            "precautions": "Rotate crops away from tomato/potato, mulch soil to reduce splash, water at the base, and remove infected lower leaves.",
            "expert": "Consult an agricultural expert if lower-leaf blight rapidly progresses up the plant.",
        },
        "hi": {
            "description": "आलू और टमाटर में फफूंद (Alternaria solani) से होने वाला अगेती झुलसा रोग।",
            "symptoms": "पुरानी निचली पत्तियों पर गोल छल्लेदार ('टारगेट-बोर्ड' जैसे) गहरे भूरे धब्बे।",
            "precautions": "फसल चक्र अपनाएँ, मल्चिंग करें, जड़ों के पास सिंचाई करें और संक्रमित निचली पत्तियाँ हटा दें।",
            "expert": "यदि रोग ऊपर की पत्तियों तक तेजी से बढ़े तो कृषि विशेषज्ञ से परामर्श लें।",
        },
    },
    "Late_blight": {
        "en": {
            "description": "A fast-spreading oomycete disease (Phytophthora infestans) affecting potato and tomato in cool, wet weather.",
            "symptoms": "Large, irregular water-soaked dark blotches on leaves, often with white mould growth on the underside in humid conditions.",
            "precautions": "Plant certified healthy seed tubers/transplants, ensure good drainage and airflow, and destroy cull piles.",
            "expert": "Seek immediate advice from a local agricultural officer because Late Blight can devastate crops within days under wet weather.",
        },
        "hi": {
            "description": "ठंडे और नम मौसम में आलू व टमाटर में तेजी से फैलने वाला पछेती झुलसा (Late Blight) रोग।",
            "symptoms": "पत्तियों पर बड़े, अनियमित पानी-भीगे गहरे धब्बे और नमी में पत्ती के नीचे सफेद फफूंद।",
            "precautions": "प्रमाणित स्वस्थ बीज/कंद उपयोग करें, जल निकासी ठीक रखें और खेत में हवा का प्रवाह बनाए रखें।",
            "expert": "यह रोग बहुत तेजी से फसल नष्ट कर सकता है, इसलिए तुरंत कृषि अधिकारी से संपर्क करें।",
        },
    },
    "Leaf_scorch": {
        "en": {
            "description": "A fungal leaf disease of strawberry caused by Diplocarpon earlianum.",
            "symptoms": "Dark purple spots that enlarge and merge, giving leaves a scorched or reddish-brown appearance.",
            "precautions": "Remove old infected leaves after harvest, avoid overhead irrigation, and space plants for quick drying.",
            "expert": "Consult a berry specialist if runners and crowns show stress alongside leaf scorch.",
        },
        "hi": {
            "description": "स्ट्रॉबेरी में फफूंद (Diplocarpon earlianum) से होने वाला पत्ती झुलसा रोग।",
            "symptoms": "गहरे बैंगनी धब्बे जो आपस में मिलकर पत्ती को जले हुए जैसा भूरा-लाल बना देते हैं।",
            "precautions": "कटाई के बाद पुरानी संक्रमित पत्तियाँ हटाएँ, ऊपर से पानी न दें और पौधों के बीच पर्याप्त दूरी रखें।",
            "expert": "यदि नए पौधों में भी यही लक्षण दिखें तो बागवानी विशेषज्ञ से सलाह लें।",
        },
    },
    "Leaf_Mold": {
        "en": {
            "description": "A fungal disease of tomato (Passalora fulva) especially common in humid greenhouses or polyhouses.",
            "symptoms": "Pale green/yellowish spots on upper leaf surfaces with olive-green to velvety mould underneath.",
            "precautions": "Increase ventilation, lower humidity, avoid wetting leaves, and use resistant tomato varieties.",
            "expert": "Consult a protected-cultivation expert if humidity cannot be reduced in your polyhouse.",
        },
        "hi": {
            "description": "टमाटर का फफूंद रोग जो विशेष रूप से अधिक नमी वाले पॉलीहाउस या ग्रीनहाउस में होता है।",
            "symptoms": "पत्ती के ऊपर हल्के पीले धब्बे और नीचे की सतह पर जैतून-हरे रंग की मखमली फफूंद।",
            "precautions": "वेंटिलेशन बढ़ाएँ, नमी कम रखें, पत्तियों को गीला न करें और प्रतिरोधी किस्में उगाएँ।",
            "expert": "यदि ग्रीनहाउस में रोग नियंत्रण से बाहर हो तो कृषि विशेषज्ञ से सलाह लें।",
        },
    },
    "Septoria_leaf_spot": {
        "en": {
            "description": "A fungal disease of tomato caused by Septoria lycopersici that spreads through splashing water.",
            "symptoms": "Numerous small circular spots with dark borders and light grey centers on lower leaves.",
            "precautions": "Mulch soil, stake plants off the ground, water at the soil line, and rotate away from tomatoes.",
            "expert": "Consult an extension officer if leaf drop exposes developing tomatoes to sunscald.",
        },
        "hi": {
            "description": "टमाटर में फफूंद (Septoria lycopersici) से होने वाला पत्ती धब्बा रोग।",
            "symptoms": "निचली पत्तियों पर गहरे किनारों और हल्के स्लेटी केंद्र वाले कई छोटे गोल धब्बे।",
            "precautions": "मल्चिंग करें, पौधों को सहारा दें, जड़ों में पानी दें और फसल चक्र अपनाएँ।",
            "expert": "यदि पत्तियाँ अधिक झड़ने लगें तो कृषि विशेषज्ञ से संपर्क करें।",
        },
    },
    "Spider_mites": {
        "en": {
            "description": "Tiny sap-sucking arachnid pests (Two-spotted spider mites) that thrive in hot, dry, dusty conditions.",
            "symptoms": "Fine yellow/white stippling on leaves, bronzing, and delicate webbing on the underside of leaves.",
            "precautions": "Keep plants well-watered to reduce drought stress, control field dust, and encourage natural predators.",
            "expert": "Consult an entomologist or local agricultural officer for safe integrated pest management (IPM) options.",
        },
        "hi": {
            "description": "गर्म और सूखे मौसम में पत्तियों का रस चूसने वाले छोटे मकड़ी कीट (Spider Mites)।",
            "symptoms": "पत्तियों पर बारीक पीले-सफेद बिंदु और पत्ती के नीचे हल्का जाला।",
            "precautions": "पौधों में पानी की कमी न होने दें, धूल कम रखें और मित्र कीटों को बढ़ावा दें।",
            "expert": "सुरक्षित एकीकृत कीट प्रबंधन (IPM) के लिए कृषि विशेषज्ञ से सलाह लें।",
        },
    },
    "Target_Spot": {
        "en": {
            "description": "A fungal disease of tomato caused by Corynespora cassiicola favouring warm, humid weather.",
            "symptoms": "Brown necrotic lesions with concentric rings that can coalesce and cause leaf yellowing.",
            "precautions": "Improve airflow through pruning/staking, avoid overhead watering, and remove infected debris.",
            "expert": "Consult an agricultural advisor if lesions appear on stems and fruit as well as leaves.",
        },
        "hi": {
            "description": "गर्म और नम मौसम में टमाटर को प्रभावित करने वाला फफूंद जनित टारगेट स्पॉट रोग।",
            "symptoms": "गोल छल्लों वाले भूरे धब्बे जो बाद में पत्ती को पीला कर देते हैं।",
            "precautions": "पौधों को सहारा देकर हवा का प्रवाह बढ़ाएँ और संक्रमित पत्तियाँ हटा दें।",
            "expert": "यदि तने और फलों पर भी धब्बे दिखें तो कृषि सलाहकार से संपर्क करें।",
        },
    },
    "Yellow_Leaf_Curl_Virus": {
        "en": {
            "description": "A viral disease of tomato (TYLCV) transmitted by whiteflies (Bemisia tabaci).",
            "symptoms": "Upward curling of leaf margins, yellowing between veins, and severely stunted plant growth.",
            "precautions": "Use virus-resistant varieties, protect seedlings with insect-proof netting, and manage whiteflies early.",
            "expert": "Consult a plant pathologist or extension office; infected plants cannot be cured once viral infection is systemic.",
        },
        "hi": {
            "description": "सफेद मक्खी (Whitefly) द्वारा फैलने वाला टमाटर का विषाणु (वायरस) रोग।",
            "symptoms": "पत्तियों का ऊपर की ओर मुड़ना, पीला पड़ना और पौधे की बढ़वार रुक जाना।",
            "precautions": "वायरस-प्रतिरोधी किस्में लगाएँ, नर्सरी को जाली से ढकें और सफेद मक्खी की निगरानी करें।",
            "expert": "वायरस रोग का सीधा इलाज नहीं होता; उचित सलाह के लिए कृषि अधिकारी से संपर्क करें।",
        },
    },
    "Tomato_mosaic_virus": {
        "en": {
            "description": "A contagious viral disease (ToMV) spread easily via contaminated hands, tools, and infected plant debris.",
            "symptoms": "Light and dark green mottled ('mosaic') patterns on leaves, sometimes with fern-like distortion.",
            "precautions": "Wash hands and sanitise tools regularly, use certified virus-free seed, and remove infected plants carefully.",
            "expert": "Consult an agricultural extension specialist for sanitation protocols before replanting.",
        },
        "hi": {
            "description": "संक्रमित हाथों, औजारों और पौधों के संपर्क से फैलने वाला टमाटर मोज़ेक वायरस रोग।",
            "symptoms": "पत्तियों पर हल्के और गहरे हरे रंग के धब्बेदार (मोज़ेक) पैटर्न और पत्तियों का विकृत होना।",
            "precautions": "हाथ और औजार साफ रखें, प्रमाणित बीज उपयोग करें और संक्रमित पौधों को अलग करें।",
            "expert": "दोबारा रोपाई से पहले खेत की स्वच्छता हेतु कृषि विशेषज्ञ से सलाह लें।",
        },
    },
}


def get_disease_info(class_name, lang="en"):
    """
    Return reliable, bilingual disease information for a given PlantVillage class name.

    Args:
        class_name: Exact folder/class name (e.g., 'Tomato___Early_blight').
        lang: 'en' for English or 'hi' for Hindi.

    Returns:
        Dictionary with crop, condition, is_healthy, description, symptoms, precautions, expert.
    """
    crop, condition, is_healthy = parse_class_label(class_name)
    lang = lang if lang in ("en", "hi") else "en"

    # Match the most specific condition key inside class_name
    matched_key = "healthy" if is_healthy else None
    if matched_key is None:
        for key in CONDITION_KNOWLEDGE:
            if key != "healthy" and key.lower() in class_name.lower():
                matched_key = key
                break

    if matched_key and matched_key in CONDITION_KNOWLEDGE:
        entry = CONDITION_KNOWLEDGE[matched_key][lang]
    else:
        entry = {
            "description": f"{crop} - {condition}.",
            "symptoms": "Visible leaf discoloration, spotting, or lesion patterns.",
            "precautions": "Isolate affected foliage, avoid overhead watering, and maintain field hygiene.",
            "expert": "Consult a local agricultural extension officer for accurate field diagnosis.",
        }

    return {
        "crop": crop,
        "condition": condition,
        "is_healthy": is_healthy,
        "description": entry["description"],
        "symptoms": entry["symptoms"],
        "precautions": entry["precautions"],
        "expert": entry["expert"],
    }
