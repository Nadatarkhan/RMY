# Representative Meteorological Years (RMYs): 1214 cities

20 US cities, one per US climate zone (ASHRAE 169, 1A to 8), 20 international cities, 56 world
capitals, 20 US state capitals, 100 more capitals and major cities, 100 more US major cities, 184
more US cities and 714 US stations with ASHRAE design conditions. Each is the city's ISO 15927-4 TMY with the heat waves and cold spells of its peak
years inserted (Tarkhan et al. 2025), built end to end from a NOAA station number with this
repository's code:

1. **AMYs**: the 15 most recent complete years of NOAA Global Hourly observations, with NSRDB (GOES
   v4) solar radiation in the US; Anchorage and Fairbanks, outside NSRDB's coverage, use PVGIS-ERA5.
   International cities use PVGIS-SARAH3 or PVGIS-ERA5 (NSRDB for Mexico City).
2. **TMY**: ISO 15927-4 from those AMYs (`tmy/`). The TMYs of the 216 cities with future files are in
   [`../TMY`](../TMY).
3. **RMY**: heat waves and cold spells detected with thresholds, GNN and EVT, the peak years' events
   inserted, and monthly means rebalanced within each month and, where a month is full of events,
   in the month before and after (at most 0.5 °C each; `rmy/`).

Months filled by long cold spells (e.g. Helena February, Boston February, Miami December) stay colder
than the TMY: their remaining difference is the inserted extreme itself. Each RMY's `COMMENTS 2` line
records the AMY years and the peak heat and cold years.

## United States

| City | Zone | NOAA station | AMY years | Solar | File |
|---|---|---|---|---|---|
| Miami FL | 1A | 722020-12839 Miami International Airport | 2010-2024 | NSRDB | `Miami_FL_RMY_2010-2024.epw` |
| Houston TX | 2A | 722430-12960 G Bush Intercontinental Ap/Houston Ap | 2010-2024 | NSRDB | `Houston_TX_RMY_2010-2024.epw` |
| Phoenix AZ | 2B | 722780-23183 Phoenix Sky Harbor Intl Airport | 2010-2024 | NSRDB | `Phoenix_AZ_RMY_2010-2024.epw` |
| Atlanta GA | 3A | 722190-13874 Hartsfield-Jackson Atlanta Intl Ap | 2010-2024 | NSRDB | `Atlanta_GA_RMY_2010-2024.epw` |
| Las Vegas NV | 3B | 723860-23169 Mccarran International Airport | 2010-2024 | NSRDB | `Las_Vegas_NV_RMY_2010-2024.epw` |
| Los Angeles CA | 3B | 722950-23174 Los Angeles International Airport | 2010-2024 | NSRDB | `Los_Angeles_CA_RMY_2010-2024.epw` |
| San Francisco CA | 3C | 724940-23234 San Francisco International Airport | 2010-2024 | NSRDB | `San_Francisco_CA_RMY_2010-2024.epw` |
| New York NY | 4A | 744860-94789 John F Kennedy International Airport | 2010-2024 | NSRDB | `New_York_NY_RMY_2010-2024.epw` |
| Washington Dulles VA | 4A | 724030-93738 Washington Dulles International Ap | 2010-2024 | NSRDB | `Washington_Dulles_VA_RMY_2010-2024.epw` |
| Albuquerque NM | 4B | 723650-23050 Albuquerque Intl Sunport Airport | 2010-2024 | NSRDB | `Albuquerque_NM_RMY_2010-2024.epw` |
| Portland OR | 4C | 726980-24229 Portland International Airport | 2010-2024 | NSRDB | `Portland_OR_RMY_2010-2024.epw` |
| Seattle WA | 4C | 727930-24233 Seattle-Tacoma International Airport | 2010-2024 | NSRDB | `Seattle_WA_RMY_2010-2024.epw` |
| Boston MA | 5A | 725090-14739 Gen E L Logan International Airport | 2010-2024 | NSRDB | `Boston_MA_RMY_2010-2024.epw` |
| Chicago IL | 5A | 725300-94846 Chicago O'Hare International Airport | 2010-2024 | NSRDB | `Chicago_IL_RMY_2010-2024.epw` |
| Denver CO | 5B | 725650-03017 Denver International Airport | 2009-2024 | NSRDB | `Denver_CO_RMY_2009-2024.epw` |
| Minneapolis MN | 6A | 726580-14922 Minneapolis-St Paul International Ap | 2010-2024 | NSRDB | `Minneapolis_MN_RMY_2010-2024.epw` |
| Helena MT | 6B | 727720-24144 Helena Regional Airport | 2009-2024 | NSRDB | `Helena_MT_RMY_2009-2024.epw` |
| Anchorage AK | 7 | 702730-26451 Ted Stevens Anchorage Intl | 2008-2022 | PVGIS-ERA5 | `Anchorage_AK_RMY_2008-2022.epw` |
| Duluth MN | 7 | 727450-14913 Duluth International Airport | 2010-2024 | NSRDB | `Duluth_MN_RMY_2010-2024.epw` |
| Fairbanks AK | 8 | 702610-26411 Fairbanks International | 2007-2022 | PVGIS-ERA5 | `Fairbanks_AK_RMY_2007-2022.epw` |

## International

Lagos has 11 usable years and Dhaka 14; the others have 15. New Delhi, added later with half-hour time-zone support, is listed under World capitals. Climate
classes are the approximate Köppen-Geiger class of each city.

| City | Country | Climate (Köppen) | NOAA station | AMY years | Solar | File |
|---|---|---|---|---|---|---|
| Singapore | Singapore | Af | 486980-99999 Singapore Changi Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Singapore_SG_RMY_2009-2023.epw` |
| Lagos | Nigeria | Aw | 652010-99999 Murtala Muhammed | 2009-2023 (11 years) | PVGIS-SARAH3 | `Lagos_NG_RMY_2009-2023.epw` |
| Bangkok | Thailand | Aw | 484590-99999 Chon Buri/Sattahip / Suvarnabhumi Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Bangkok_TH_RMY_2009-2023.epw` |
| Dhaka | Bangladesh | Aw | 419220-99999 Hazrat Shahjalal Intl | 2008-2023 (14 years) | PVGIS-ERA5 | `Dhaka_BD_RMY_2008-2023.epw` |
| Nairobi | Kenya | Cwb | 637400-99999 Jkia / Nairobi Jomo Kenyatta Intl | 2007-2023 (15 years) | PVGIS-SARAH3 | `Nairobi_KE_RMY_2007-2023.epw` |
| Mexico City | Mexico | Cwb | 766793-99999 Licenciado Benito Juarez Intl / Mexico City Intl | 2010-2024 (15 years) | NSRDB | `Mexico_City_MX_RMY_2010-2024.epw` |
| Karachi | Pakistan | BWh | 417800-99999 Jinnah Intl | 2008-2023 (15 years) | PVGIS-ERA5 | `Karachi_PK_RMY_2008-2023.epw` |
| Riyadh | Saudi Arabia | BWh | 404370-99999 King Khaled Intl | 2009-2023 (15 years) | PVGIS-SARAH3 | `Riyadh_SA_RMY_2009-2023.epw` |
| Dubai | United Arab Emirates | BWh | 411940-99999 Dubai Intl | 2009-2023 (15 years) | PVGIS-SARAH3 | `Dubai_AE_RMY_2009-2023.epw` |
| Cairo | Egypt | BWh | 623660-99999 Cairo Intl | 2009-2023 (15 years) | PVGIS-SARAH3 | `Cairo_EG_RMY_2009-2023.epw` |
| Madrid | Spain | Csa/BSk | 082210-99999 Adolfo Suarez Madrid Barajas | 2009-2023 (15 years) | PVGIS-SARAH3 | `Madrid_ES_RMY_2009-2023.epw` |
| Cape Town | South Africa | Csb | 688160-99999 Cape Town Intl | 2009-2023 (15 years) | PVGIS-SARAH3 | `Cape_Town_ZA_RMY_2009-2023.epw` |
| Sao Paulo | Brazil | Cfa | 830750-99999 Guarulhos Gov Andre Franco Montoro | 2008-2022 (15 years) | PVGIS-SARAH3 | `Sao_Paulo_BR_RMY_2008-2022.epw` |
| Buenos Aires | Argentina | Cfa | 875760-99999 Ministro Pistarini | 2008-2022 (15 years) | PVGIS-SARAH3 | `Buenos_Aires_AR_RMY_2008-2022.epw` |
| Sydney | Australia | Cfa | 947670-99999 Sydney Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Sydney_AU_RMY_2009-2023.epw` |
| Tokyo | Japan | Cfa | 476710-99999 Tokyo Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Tokyo_JP_RMY_2009-2023.epw` |
| London | United Kingdom | Cfb | 037720-99999 London Heathrow | 2009-2023 (15 years) | PVGIS-SARAH3 | `London_GB_RMY_2009-2023.epw` |
| Beijing | China | Dwa | 545110-99999 Beijing - Capital International Airport | 2009-2023 (15 years) | PVGIS-ERA5 | `Beijing_CN_RMY_2009-2023.epw` |
| Moscow | Russia | Dfb | 275155-99999 Sheremetyevo | 2009-2023 (15 years) | PVGIS-SARAH3 | `Moscow_RU_RMY_2009-2023.epw` |
| Helsinki | Finland | Dfb | 029740-99999 Helsinki Vantaa | 2009-2023 (15 years) | PVGIS-SARAH3 | `Helsinki_FI_RMY_2009-2023.epw` |

## World capitals (56)

Built in November 2026 with the fixed AMY code (sky cover filled in every hour, corrupt temperature reports removed;
see [`../QA.md`](../QA.md)). For each capital, the nearby NOAA stations were scored on the size of their yearly
records for 2009-2024. The main airport or city station with the most complete record was used; distances and
elevation differences from the city centre are in the QA summary. Solar radiation is PVGIS-SARAH3 or PVGIS-ERA5,
and NSRDB in the Americas, except Santiago (PVGIS-ERA5) and Montevideo and Asunción (PVGIS-SARAH3), which are
outside NSRDB. Kinshasa, Kampala and Kathmandu have 10 usable years, Accra and Maputo 11; the others have 15. Kabul's station
stopped reporting in November 2021, so its years are 2006-2020. Myanmar is represented by Yangon, its largest city and
former capital: the station at Naypyidaw (Pyinmana) has only 3 usable years. The six capitals in half-hour and
45-minute time zones (New Delhi, Colombo, Tehran, Kabul, Kathmandu, Yangon) carry their fractional offset in the EPW
header (e.g. 5.5, 5.75). Not included: capitals whose stations had fewer than 10 complete years
(Abuja, Addis Ababa, Luanda, Windhoek) or reported only every 3 hours (Tbilisi, Islamabad after 2019).

### Europe (12)

| City | Country | Climate (Köppen) | NOAA station | AMY years | Solar | File |
|---|---|---|---|---|---|---|
| Paris | France | Cfb | 071490-99999 Orly | 2008-2023 (15 years) | PVGIS-SARAH3 | `Paris_FR_RMY_2008-2023.epw` |
| Berlin | Germany | Cfb | 103850-99999 Schonefeld / Brandenburg | 2009-2023 (15 years) | PVGIS-SARAH3 | `Berlin_DE_RMY_2009-2023.epw` |
| Rome | Italy | Csa | 162390-99999 Ciampino | 2009-2023 (15 years) | PVGIS-SARAH3 | `Rome_IT_RMY_2009-2023.epw` |
| Vienna | Austria | Cfb | 110360-99999 Wien Schwechat | 2009-2023 (15 years) | PVGIS-SARAH3 | `Vienna_AT_RMY_2009-2023.epw` |
| Warsaw | Poland | Dfb | 123750-99999 Okecie / Warsaw Chopin | 2009-2023 (15 years) | PVGIS-SARAH3 | `Warsaw_PL_RMY_2009-2023.epw` |
| Stockholm | Sweden | Dfb | 024640-99999 Bromma | 2009-2023 (15 years) | PVGIS-SARAH3 | `Stockholm_SE_RMY_2009-2023.epw` |
| Oslo | Norway | Dfb | 014920-99999 Oslo-Blindern | 2007-2023 (15 years) | PVGIS-SARAH3 | `Oslo_NO_RMY_2007-2023.epw` |
| Athens | Greece | Csa | 167161-99999 Eleftherios Venizelos Intl | 2009-2023 (15 years) | PVGIS-SARAH3 | `Athens_GR_RMY_2009-2023.epw` |
| Lisbon | Portugal | Csa | 085360-99999 Lisboa | 2009-2023 (15 years) | PVGIS-SARAH3 | `Lisbon_PT_RMY_2009-2023.epw` |
| Dublin | Ireland | Cfb | 039690-99999 Dublin | 2009-2023 (15 years) | PVGIS-SARAH3 | `Dublin_IE_RMY_2009-2023.epw` |
| Reykjavik | Iceland | Cfc | 040300-99999 Reykjavik | 2009-2023 (15 years) | PVGIS-SARAH3 | `Reykjavik_IS_RMY_2009-2023.epw` |
| Bucharest | Romania | Dfa | 154200-99999 Baneasa Aurel Vlaicu | 2009-2023 (15 years) | PVGIS-SARAH3 | `Bucharest_RO_RMY_2009-2023.epw` |

### Middle East and Central Asia (10)

| City | Country | Climate (Köppen) | NOAA station | AMY years | Solar | File |
|---|---|---|---|---|---|---|
| Ankara | Turkey | BSk | 171280-99999 Esenboga | 2009-2023 (15 years) | PVGIS-SARAH3 | `Ankara_TR_RMY_2009-2023.epw` |
| Amman | Jordan | BSh | 402700-99999 Marka Intl | 2009-2023 (15 years) | PVGIS-SARAH3 | `Amman_JO_RMY_2009-2023.epw` |
| Kuwait City | Kuwait | BWh | 405820-99999 Kuwait Intl | 2009-2023 (15 years) | PVGIS-SARAH3 | `Kuwait_City_KW_RMY_2009-2023.epw` |
| Doha | Qatar | BWh | 411700-99999 Doha Intl | 2009-2023 (15 years) | PVGIS-SARAH3 | `Doha_QA_RMY_2009-2023.epw` |
| Muscat | Oman | BWh | 412560-99999 Seeb Intl / Muscat Intl | 2009-2023 (15 years) | PVGIS-SARAH3 | `Muscat_OM_RMY_2009-2023.epw` |
| Tashkent | Uzbekistan | Csa | 384570-99999 Yuzhny / Tashkent Islam Karimov Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Tashkent_UZ_RMY_2009-2023.epw` |
| Astana | Kazakhstan | Dfb | 351880-99999 Astana Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Astana_KZ_RMY_2009-2023.epw` |
| Baku | Azerbaijan | BSk | 378640-99999 Heydar Aliyev | 2009-2023 (15 years) | PVGIS-SARAH3 | `Baku_AZ_RMY_2009-2023.epw` |
| Tehran | Iran | BSk | 407540-99999 Mehrabad Intl | 2009-2023 (15 years) | PVGIS-SARAH3 | `Tehran_IR_RMY_2009-2023.epw` |
| Kabul | Afghanistan | BSk | 409480-99999 Kabul Intl | 2006-2020 (15 years) | PVGIS-ERA5 | `Kabul_AF_RMY_2006-2020.epw` |

### Africa (9)

| City | Country | Climate (Köppen) | NOAA station | AMY years | Solar | File |
|---|---|---|---|---|---|---|
| Algiers | Algeria | Csa | 603900-99999 Houari Boumediene | 2009-2023 (15 years) | PVGIS-SARAH3 | `Algiers_DZ_RMY_2009-2023.epw` |
| Rabat | Morocco | Csa | 601350-99999 Rabat Sale Intl | 2007-2023 (15 years) | PVGIS-SARAH3 | `Rabat_MA_RMY_2007-2023.epw` |
| Tunis | Tunisia | Csa | 607150-99999 Carthage | 2009-2023 (15 years) | PVGIS-SARAH3 | `Tunis_TN_RMY_2009-2023.epw` |
| Dakar | Senegal | BSh | 616410-99999 Leopold Sedar Senghor Intl | 2009-2023 (15 years) | PVGIS-SARAH3 | `Dakar_SN_RMY_2009-2023.epw` |
| Accra | Ghana | Aw | 654720-99999 Kotoka Intl | 2010-2023 (11 years) | PVGIS-SARAH3 | `Accra_GH_RMY_2010-2023.epw` |
| Kinshasa | DR Congo | Aw | 642100-99999 Ndjili Intl | 2011-2023 (10 years) | PVGIS-SARAH3 | `Kinshasa_CD_RMY_2011-2023.epw` |
| Kampala | Uganda | Af | 637050-99999 Entebbe Intl | 2007-2023 (10 years) | PVGIS-SARAH3 | `Kampala_UG_RMY_2007-2023.epw` |
| Antananarivo | Madagascar | Cwb | 670830-99999 Ivato | 2009-2023 (15 years) | PVGIS-SARAH3 | `Antananarivo_MG_RMY_2009-2023.epw` |
| Maputo | Mozambique | Aw | 673410-99999 Maputo | 2007-2023 (11 years) | PVGIS-SARAH3 | `Maputo_MZ_RMY_2007-2023.epw` |

### Asia-Pacific (14)

| City | Country | Climate (Köppen) | NOAA station | AMY years | Solar | File |
|---|---|---|---|---|---|---|
| Seoul | South Korea | Dwa | 471100-99999 Gimpo | 2009-2023 (15 years) | PVGIS-ERA5 | `Seoul_KR_RMY_2009-2023.epw` |
| Ulaanbaatar | Mongolia | Dwc | 442920-99999 Chinggis Khaan Intl / Buyant Ukhaa Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Ulaanbaatar_MN_RMY_2009-2023.epw` |
| Taipei | Taiwan | Cfa | 466960-99999 Songshan | 2009-2023 (15 years) | PVGIS-ERA5 | `Taipei_TW_RMY_2009-2023.epw` |
| Hanoi | Vietnam | Cwa | 488200-99999 Noibai Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Hanoi_VN_RMY_2009-2023.epw` |
| Manila | Philippines | Aw | 984290-99999 Ninoy Aquino Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Manila_PH_RMY_2009-2023.epw` |
| Kuala Lumpur | Malaysia | Af | 486470-99999 Sultan Abdul Aziz Shah Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Kuala_Lumpur_MY_RMY_2009-2023.epw` |
| Jakarta | Indonesia | Am | 967490-99999 Soekarno Hatta Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Jakarta_ID_RMY_2009-2023.epw` |
| Canberra | Australia | Cfb | 949260-99999 Canberra | 2009-2023 (15 years) | PVGIS-ERA5 | `Canberra_AU_RMY_2009-2023.epw` |
| Wellington | New Zealand | Cfb | 934360-00488 Wellington Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Wellington_NZ_RMY_2009-2023.epw` |
| Phnom Penh | Cambodia | Aw | 489910-99999 Phnom Penh Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Phnom_Penh_KH_RMY_2009-2023.epw` |
| New Delhi | India | BSh | 421810-99999 Indira Gandhi Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `New_Delhi_IN_RMY_2009-2023.epw` |
| Kathmandu | Nepal | Cwa | 444540-99999 Tribhuvan Intl | 2011-2023 (10 years) | PVGIS-ERA5 | `Kathmandu_NP_RMY_2011-2023.epw` |
| Colombo | Sri Lanka | Af | 434500-99999 Bandaranaike Intl Colombo | 2009-2023 (15 years) | PVGIS-ERA5 | `Colombo_LK_RMY_2009-2023.epw` |
| Yangon | Myanmar | Am | 480970-99999 Yangon Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Yangon_MM_RMY_2009-2023.epw` |

### Americas (11)

| City | Country | Climate (Köppen) | NOAA station | AMY years | Solar | File |
|---|---|---|---|---|---|---|
| Havana | Cuba | Aw | 782240-99999 Jose Marti Intl | 2010-2024 (15 years) | NSRDB | `Havana_CU_RMY_2010-2024.epw` |
| Ottawa | Canada | Dfb | 716280-99999 Ottawa Macdonald Cartier Intl | 2010-2024 (15 years) | NSRDB | `Ottawa_CA_RMY_2010-2024.epw` |
| Guatemala City | Guatemala | Cwb | 786410-99999 La Aurora | 2010-2024 (15 years) | NSRDB | `Guatemala_City_GT_RMY_2010-2024.epw` |
| Panama City | Panama | Am | 787920-99999 Tocumen Intl | 2009-2024 (15 years) | NSRDB | `Panama_City_PA_RMY_2009-2024.epw` |
| Bogota | Colombia | Cfb | 802220-99999 El Dorado Intl | 2009-2024 (15 years) | NSRDB | `Bogota_CO_RMY_2009-2024.epw` |
| Lima | Peru | BWh | 846280-99999 Jorge Chavez Intl | 2007-2024 (15 years) | NSRDB | `Lima_PE_RMY_2007-2024.epw` |
| Brasilia | Brazil | Aw | 833780-99999 Presidente Juscelino Kubitschek | 2010-2024 (15 years) | NSRDB | `Brasilia_BR_RMY_2010-2024.epw` |
| Santo Domingo | Dominican Republic | Am | 784850-99999 De Las Americas Intl | 2009-2024 (15 years) | NSRDB | `Santo_Domingo_DO_RMY_2009-2024.epw` |
| Santiago | Chile | Csb | 855740-99999 Arturo Merino Benitez Intl | 2007-2022 (15 years) | PVGIS-ERA5 | `Santiago_CL_RMY_2007-2022.epw` |
| Montevideo | Uruguay | Cfa | 865800-99999 Carrasco Intl | 2008-2022 (15 years) | PVGIS-SARAH3 | `Montevideo_UY_RMY_2008-2022.epw` |
| Asuncion | Paraguay | Cfa | 862180-99999 Silvio Pettirossi Intl | 2008-2022 (15 years) | PVGIS-SARAH3 | `Asuncion_PY_RMY_2008-2022.epw` |

## US state capitals (20)

Twenty state capitals not already listed above, spread over ASHRAE climate zones 1A to 7, with NSRDB solar
radiation. Baton Rouge has 14 usable years (its station record starts in late 2010); the others have 15.

| City | Zone | NOAA station | AMY years | Solar | File |
|---|---|---|---|---|---|
| Honolulu HI | 1A | 911820-22521 Honolulu International Airport | 2010-2024 (15 years) | NSRDB | `Honolulu_HI_RMY_2010-2024.epw` |
| Austin TX | 2A | 722540-13904 Austin-Bergstrom Intl Airport | 2010-2024 (15 years) | NSRDB | `Austin_TX_RMY_2010-2024.epw` |
| Baton Rouge LA | 2A | 722320-13970 Baton Rouge Metro Ryan Field Airport | 2011-2024 (14 years) | NSRDB | `Baton_Rouge_LA_RMY_2011-2024.epw` |
| Tallahassee FL | 2A | 722140-93805 Tallahassee Regional Airport | 2010-2024 (15 years) | NSRDB | `Tallahassee_FL_RMY_2010-2024.epw` |
| Oklahoma City OK | 3A | 723530-13967 Will Rogers World Airport | 2010-2024 (15 years) | NSRDB | `Oklahoma_City_OK_RMY_2010-2024.epw` |
| Sacramento CA | 3B | 724830-23232 Sacramento Executive Airport | 2010-2024 (15 years) | NSRDB | `Sacramento_CA_RMY_2010-2024.epw` |
| Nashville TN | 4A | 723270-13897 Nashville International Airport | 2010-2024 (15 years) | NSRDB | `Nashville_TN_RMY_2010-2024.epw` |
| Richmond VA | 4A | 724010-13740 Richmond International Airport | 2010-2024 (15 years) | NSRDB | `Richmond_VA_RMY_2010-2024.epw` |
| Salem OR | 4C | 726940-24232 Mcnary Field Airport | 2010-2024 (15 years) | NSRDB | `Salem_OR_RMY_2010-2024.epw` |
| Columbus OH | 5A | 724280-14821 Port Columbus International Airport | 2010-2024 (15 years) | NSRDB | `Columbus_OH_RMY_2010-2024.epw` |
| Indianapolis IN | 5A | 724380-93819 Indianapolis International Airport | 2010-2024 (15 years) | NSRDB | `Indianapolis_IN_RMY_2010-2024.epw` |
| Des Moines IA | 5A | 725460-14933 Des Moines International Airport | 2009-2024 (15 years) | NSRDB | `Des_Moines_IA_RMY_2009-2024.epw` |
| Albany NY | 5A | 725180-14735 Albany International Airport | 2009-2024 (15 years) | NSRDB | `Albany_NY_RMY_2009-2024.epw` |
| Salt Lake City UT | 5B | 725720-24127 Salt Lake City International Airport | 2010-2024 (15 years) | NSRDB | `Salt_Lake_City_UT_RMY_2010-2024.epw` |
| Boise ID | 5B | 726810-24131 Boise Air Terminal/Gowen Fd Airport | 2010-2024 (15 years) | NSRDB | `Boise_ID_RMY_2010-2024.epw` |
| Santa Fe NM | 5B | 723656-23049 Santa Fe Municipal Airport | 2010-2024 (15 years) | NSRDB | `Santa_Fe_NM_RMY_2010-2024.epw` |
| Madison WI | 6A | 726410-14837 Dane Co Regional-Truax Field Airport | 2010-2024 (15 years) | NSRDB | `Madison_WI_RMY_2010-2024.epw` |
| Bismarck ND | 6A | 727640-24011 Bismarck Municipal Airport | 2010-2024 (15 years) | NSRDB | `Bismarck_ND_RMY_2010-2024.epw` |
| Cheyenne WY | 6B | 725640-24018 Cheyenne Airport | 2010-2024 (15 years) | NSRDB | `Cheyenne_WY_RMY_2010-2024.epw` |
| Juneau AK | 7 | 703810-25309 Juneau International | 2010-2024 (15 years) | NSRDB | `Juneau_AK_RMY_2010-2024.epw` |

## More capitals and major cities (100)

Built in November 2026 with the same code and QA as the world capitals above: national capitals not yet listed and
large cities, including 8 US metros outside the state-capital list. For each city, the NOAA stations within 45 km
with records from 2009 were scored on how many of their last 15 years have near-hourly reports. The nearest station
with at least 13 such years was used, and each choice was reviewed:
- In the US metros this gives the city airports (e.g. Dallas Love Field, Detroit City, St. Louis Downtown), nearer
  the urban core than the main airports.
- Toronto (Billy Bishop City Centre), Montreal (St-Hubert), Vancouver (Vancouver Intl), Prague (Ruzyně), Fukuoka and
  Monterrey use the best-scored station instead of the nearest.
- Brussels uses Brussels National: the Uccle city station has a year with only 25% of hours observed.
- Shenzhen uses its own airport (Bao'an), not Hong Kong's.

Solar radiation is PVGIS-SARAH3 or PVGIS-ERA5, and NSRDB in the Americas north of 20°S; Rio de Janeiro and Porto
Alegre use PVGIS-SARAH3 and Córdoba PVGIS-ERA5 (outside NSRDB, and for Córdoba outside SARAH-3). Most cities have 15
usable years. Lahore's station stopped reporting regularly in 2019, so its years are 2006-2018 (12 years); Kigali and
Bengaluru also have 12, Baghdad and Khartoum 13, Abu Dhabi, Tegucigalpa and Dallas 14.

Not included (see [`../QA.md`](../QA.md)): Conakry and Yaoundé (fewer than 10 complete years); Tripoli, Nouakchott,
Djibouti and Lilongwe (no station with 10 near-hourly years); Caracas, Medellín, San Salvador, La Paz and
Johannesburg, whose only long-record stations are 370-810 m above or below the city. Sixteen further cities were
built but left out to keep 100 with a regional balance, mostly for sparse records.

### Europe (17)

| City | Country | Climate (Köppen) | NOAA station | AMY years | Solar | File |
|---|---|---|---|---|---|---|
| Amsterdam | Netherlands | Cfb | 062400-99999 Schiphol | 2009-2023 (15 years) | PVGIS-SARAH3 | `Amsterdam_NL_RMY_2009-2023.epw` |
| Barcelona | Spain | Csa | 081810-99999 Barcelona | 2009-2023 (15 years) | PVGIS-SARAH3 | `Barcelona_ES_RMY_2009-2023.epw` |
| Belgrade | Serbia | Cfa | 132720-99999 Beograd | 2009-2023 (15 years) | PVGIS-SARAH3 | `Belgrade_RS_RMY_2009-2023.epw` |
| Bern | Switzerland | Cfb | 066310-99999 Bern-Zollikofen | 2009-2023 (15 years) | PVGIS-SARAH3 | `Bern_CH_RMY_2009-2023.epw` |
| Brussels | Belgium | Cfb | 064510-99999 Brussels Natl | 2009-2023 (15 years) | PVGIS-SARAH3 | `Brussels_BE_RMY_2009-2023.epw` |
| Budapest | Hungary | Cfa | 128430-99999 Budapest/Pestszentlorinc | 2009-2023 (15 years) | PVGIS-SARAH3 | `Budapest_HU_RMY_2009-2023.epw` |
| Copenhagen | Denmark | Cfb | 061800-99999 Kastrup | 2009-2023 (15 years) | PVGIS-SARAH3 | `Copenhagen_DK_RMY_2009-2023.epw` |
| Hamburg | Germany | Cfb | 101470-99999 Hamburg | 2009-2023 (15 years) | PVGIS-SARAH3 | `Hamburg_DE_RMY_2009-2023.epw` |
| Istanbul | Turkey | Csa | 170600-99999 Ataturk | 2009-2023 (15 years) | PVGIS-SARAH3 | `Istanbul_TR_RMY_2009-2023.epw` |
| Milan | Italy | Cfa | 160800-99999 Milano Linate | 2009-2023 (15 years) | PVGIS-SARAH3 | `Milan_IT_RMY_2009-2023.epw` |
| Prague | Czechia | Cfb | 115180-99999 Ruzyne | 2009-2023 (15 years) | PVGIS-SARAH3 | `Prague_CZ_RMY_2009-2023.epw` |
| Riga | Latvia | Dfb | 264225-99999 Riga | 2009-2023 (15 years) | PVGIS-SARAH3 | `Riga_LV_RMY_2009-2023.epw` |
| Saint Petersburg | Russia | Dfb | 260630-99999 Pulkovo | 2009-2023 (15 years) | PVGIS-SARAH3 | `Saint_Petersburg_RU_RMY_2009-2023.epw` |
| Sofia | Bulgaria | Cfb | 156140-99999 Sofia | 2009-2023 (15 years) | PVGIS-SARAH3 | `Sofia_BG_RMY_2009-2023.epw` |
| Tirana | Albania | Csa | 136150-99999 Tirana Rinas | 2009-2023 (15 years) | PVGIS-SARAH3 | `Tirana_AL_RMY_2009-2023.epw` |
| Vilnius | Lithuania | Dfb | 267300-99999 Vilnius Intl | 2009-2023 (15 years) | PVGIS-SARAH3 | `Vilnius_LT_RMY_2009-2023.epw` |
| Zagreb | Croatia | Cfb | 142400-99999 Zagreb\Maksimir | 2009-2023 (15 years) | PVGIS-SARAH3 | `Zagreb_HR_RMY_2009-2023.epw` |

### Middle East and Central Asia (13)

| City | Country | Climate (Köppen) | NOAA station | AMY years | Solar | File |
|---|---|---|---|---|---|---|
| Abu Dhabi | United Arab Emirates | BWh | 412160-99999 Al Bateen Executive | 2010-2023 (14 years) | PVGIS-SARAH3 | `Abu_Dhabi_AE_RMY_2010-2023.epw` |
| Ashgabat | Turkmenistan | BWk | 388800-99999 Ashgabat | 2009-2023 (15 years) | PVGIS-ERA5 | `Ashgabat_TM_RMY_2009-2023.epw` |
| Baghdad | Iraq | BWh | 406500-99999 Baghdad Intl Airport | 2011-2023 (13 years) | PVGIS-SARAH3 | `Baghdad_IQ_RMY_2011-2023.epw` |
| Beirut | Lebanon | Csa | 401000-99999 Rafic Hariri Intl | 2009-2023 (15 years) | PVGIS-SARAH3 | `Beirut_LB_RMY_2009-2023.epw` |
| Bishkek | Kyrgyzstan | Dsa | 383531-99999 Manas | 2008-2023 (15 years) | PVGIS-ERA5 | `Bishkek_KG_RMY_2008-2023.epw` |
| Dushanbe | Tajikistan | Csa | 388360-99999 Dushanbe | 2009-2023 (15 years) | PVGIS-ERA5 | `Dushanbe_TJ_RMY_2009-2023.epw` |
| Isfahan | Iran | BWk | 408000-99999 Esfahan Shahid Beheshti Intl | 2009-2023 (15 years) | PVGIS-SARAH3 | `Isfahan_IR_RMY_2009-2023.epw` |
| Izmir | Turkey | Csa | 172190-99999 Adnan Menderes | 2009-2023 (15 years) | PVGIS-SARAH3 | `Izmir_TR_RMY_2009-2023.epw` |
| Jeddah | Saudi Arabia | BWh | 410240-99999 King Abdulaziz Intl | 2009-2023 (15 years) | PVGIS-SARAH3 | `Jeddah_SA_RMY_2009-2023.epw` |
| Manama | Bahrain | BWh | 411500-99999 Bahrain Intl | 2009-2023 (15 years) | PVGIS-SARAH3 | `Manama_BH_RMY_2009-2023.epw` |
| Mashhad | Iran | BSk | 407450-99999 Mashhad Intl / Shahid Hashemi Nejad Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Mashhad_IR_RMY_2009-2023.epw` |
| Tel Aviv | Israel | Csa | 401800-99999 Ben Gurion | 2009-2023 (15 years) | PVGIS-SARAH3 | `Tel_Aviv_IL_RMY_2009-2023.epw` |
| Yerevan | Armenia | Dsa | 353946-99999 Zvartnots | 2009-2023 (15 years) | PVGIS-SARAH3 | `Yerevan_AM_RMY_2009-2023.epw` |

### Africa (13)

| City | Country | Climate (Köppen) | NOAA station | AMY years | Solar | File |
|---|---|---|---|---|---|---|
| Abidjan | Cote d'Ivoire | Aw | 655780-99999 Abidjan Felix Houphouet Boigny Intl | 2008-2023 (15 years) | PVGIS-SARAH3 | `Abidjan_CI_RMY_2008-2023.epw` |
| Alexandria | Egypt | BWh | 623180-99999 Alexandria Intl | 2008-2022 (15 years) | PVGIS-SARAH3 | `Alexandria_EG_RMY_2008-2022.epw` |
| Bamako | Mali | BSh | 612910-99999 Senou / President Modibo Keita | 2009-2023 (15 years) | PVGIS-SARAH3 | `Bamako_ML_RMY_2009-2023.epw` |
| Dar es Salaam | Tanzania | Aw | 638940-99999 Mwalimu Julius K Nyerere Intl | 2007-2023 (15 years) | PVGIS-SARAH3 | `Dar_es_Salaam_TZ_RMY_2007-2023.epw` |
| Gaborone | Botswana | BSh | 682400-99999 Sir Seretse Khama Intl | 2008-2023 (15 years) | PVGIS-SARAH3 | `Gaborone_BW_RMY_2008-2023.epw` |
| Khartoum | Sudan | BWh | 627210-99999 Khartoum | 2008-2020 (13 years) | PVGIS-SARAH3 | `Khartoum_SD_RMY_2008-2020.epw` |
| Kigali | Rwanda | Aw | 643870-99999 Kigali Intl | 2010-2023 (12 years) | PVGIS-SARAH3 | `Kigali_RW_RMY_2010-2023.epw` |
| Libreville | Gabon | Am | 645000-99999 Leon M Ba | 2009-2023 (15 years) | PVGIS-SARAH3 | `Libreville_GA_RMY_2009-2023.epw` |
| Lomé | Togo | Aw | 653870-99999 Gnassingbe Eyadema Intl | 2009-2023 (15 years) | PVGIS-SARAH3 | `Lome_TG_RMY_2009-2023.epw` |
| Mombasa | Kenya | As | 638200-99999 Mombasa Moi Intl | 2009-2023 (15 years) | PVGIS-SARAH3 | `Mombasa_KE_RMY_2009-2023.epw` |
| Niamey | Niger | BWh | 610520-99999 Diori Hamani | 2009-2023 (15 years) | PVGIS-SARAH3 | `Niamey_NE_RMY_2009-2023.epw` |
| Ouagadougou | Burkina Faso | BSh | 655030-99999 Ouagadougou | 2009-2023 (15 years) | PVGIS-SARAH3 | `Ouagadougou_BF_RMY_2009-2023.epw` |
| Port Louis | Mauritius | Am | 619900-99999 Sir Seewoosagur Ramgoolam Intl | 2009-2023 (15 years) | PVGIS-SARAH3 | `Port_Louis_MU_RMY_2009-2023.epw` |

### South Asia (8)

| City | Country | Climate (Köppen) | NOAA station | AMY years | Solar | File |
|---|---|---|---|---|---|---|
| Ahmedabad | India | BSh | 426470-99999 Ahmedabad / Sardar Vallabhbhai Patel Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Ahmedabad_IN_RMY_2009-2023.epw` |
| Bengaluru | India | Aw | 427056-99999 Bangaluru Intl Airport / Kempegowda Intl | 2009-2023 (12 years) | PVGIS-ERA5 | `Bengaluru_IN_RMY_2009-2023.epw` |
| Chennai | India | As | 432790-99999 Chennai Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Chennai_IN_RMY_2009-2023.epw` |
| Hyderabad | India | BSh | 431280-99999 Begumpet Airport / Hyderabad Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Hyderabad_IN_RMY_2009-2023.epw` |
| Kolkata | India | Aw | 428090-99999 Netaji Subhash Chandra Bose Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Kolkata_IN_RMY_2009-2023.epw` |
| Lahore | Pakistan | BSh | 416410-99999 Allama Iqbal Intl | 2006-2018 (12 years) | PVGIS-ERA5 | `Lahore_PK_RMY_2006-2018.epw` |
| Malé | Maldives | Am | 435550-99999 Male Intl / Velana Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Male_MV_RMY_2009-2023.epw` |
| Mumbai | India | Am | 430030-99999 Chhatrapati Shivaji Maharaj Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Mumbai_IN_RMY_2009-2023.epw` |

### East Asia (14)

| City | Country | Climate (Köppen) | NOAA station | AMY years | Solar | File |
|---|---|---|---|---|---|---|
| Busan | South Korea | Cfa | 471530-99999 Gimhae Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Busan_KR_RMY_2009-2023.epw` |
| Chengdu | China | Cwa | 562940-99999 Shuangliu | 2009-2023 (15 years) | PVGIS-ERA5 | `Chengdu_CN_RMY_2009-2023.epw` |
| Chongqing | China | Cfa | 575160-99999 Jiangbei | 2009-2023 (15 years) | PVGIS-ERA5 | `Chongqing_CN_RMY_2009-2023.epw` |
| Fukuoka | Japan | Cfa | 478080-99999 Fukuoka | 2009-2023 (15 years) | PVGIS-ERA5 | `Fukuoka_JP_RMY_2009-2023.epw` |
| Guangzhou | China | Cfa | 592870-99999 Baiyun Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Guangzhou_CN_RMY_2009-2023.epw` |
| Harbin | China | Dwa | 541611-99999 Taiping | 2009-2023 (15 years) | PVGIS-ERA5 | `Harbin_CN_RMY_2009-2023.epw` |
| Hong Kong | Hong Kong | Cwa | 450070-99999 Hong Kong Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Hong_Kong_HK_RMY_2009-2023.epw` |
| Osaka | Japan | Cfa | 477720-99999 Osaka | 2009-2023 (15 years) | PVGIS-ERA5 | `Osaka_JP_RMY_2009-2023.epw` |
| Sapporo | Japan | Dfa | 474120-99999 Sapporo | 2009-2023 (15 years) | PVGIS-ERA5 | `Sapporo_JP_RMY_2009-2023.epw` |
| Shanghai | China | Cfa | 583670-99999 Hongqiao Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Shanghai_CN_RMY_2009-2023.epw` |
| Shenzhen | China | Cwa | 594930-99999 Baoan Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Shenzhen_CN_RMY_2009-2023.epw` |
| Urumqi | China | BSk | 514635-99999 Diwopu | 2009-2023 (15 years) | PVGIS-ERA5 | `Urumqi_CN_RMY_2009-2023.epw` |
| Wuhan | China | Cfa | 574940-99999 Tianhe | 2009-2023 (15 years) | PVGIS-ERA5 | `Wuhan_CN_RMY_2009-2023.epw` |
| Xi'an | China | BSk | 570360-99999 Xianyang | 2009-2023 (15 years) | PVGIS-ERA5 | `Xian_CN_RMY_2009-2023.epw` |

### Southeast Asia and Oceania (10)

| City | Country | Climate (Köppen) | NOAA station | AMY years | Solar | File |
|---|---|---|---|---|---|---|
| Adelaide | Australia | Csa | 946720-99999 Adelaide Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Adelaide_AU_RMY_2009-2023.epw` |
| Auckland | New Zealand | Cfb | 931190-99999 Auckland Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Auckland_NZ_RMY_2009-2023.epw` |
| Bandar Seri Begawan | Brunei | Af | 963150-99999 Brunei Intl | 2008-2023 (15 years) | PVGIS-ERA5 | `Bandar_Seri_Begawan_BN_RMY_2008-2023.epw` |
| Brisbane | Australia | Cfa | 945780-99999 Brisbane Airport | 2009-2023 (15 years) | PVGIS-ERA5 | `Brisbane_AU_RMY_2009-2023.epw` |
| Cebu | Philippines | Am | 986460-99999 Mactan Cebu Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Cebu_PH_RMY_2009-2023.epw` |
| Darwin | Australia | Aw | 941200-99999 Darwin Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Darwin_AU_RMY_2009-2023.epw` |
| Ho Chi Minh City | Vietnam | Aw | 489000-99999 Tan Son Nhat Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Ho_Chi_Minh_City_VN_RMY_2009-2023.epw` |
| Melbourne | Australia | Cfb | 948660-99999 Melbourne Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Melbourne_AU_RMY_2009-2023.epw` |
| Perth | Australia | Csa | 946100-99999 Perth Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Perth_AU_RMY_2009-2023.epw` |
| Suva | Fiji | Af | 916830-99999 Nausori Intl | 2009-2023 (15 years) | PVGIS-ERA5 | `Suva_FJ_RMY_2009-2023.epw` |

### Americas (17)

| City | Country | Climate (Köppen) | NOAA station | AMY years | Solar | File |
|---|---|---|---|---|---|---|
| Calgary | Canada | Dfb | 718770-99999 Calgary Intl | 2009-2024 (15 years) | NSRDB | `Calgary_CA_RMY_2009-2024.epw` |
| Georgetown | Guyana | Af | 810020-10502 Georgetown | 2010-2024 (15 years) | NSRDB | `Georgetown_GY_RMY_2010-2024.epw` |
| Guadalajara | Mexico | Cwa | 766133-99999 Don Miguel Hidalgo Y Costilla Intl / Guadalajara Intl | 2010-2024 (15 years) | NSRDB | `Guadalajara_MX_RMY_2010-2024.epw` |
| Kingston | Jamaica | Aw | 783970-99999 Norman Manley Intl | 2010-2024 (15 years) | NSRDB | `Kingston_JM_RMY_2010-2024.epw` |
| Managua | Nicaragua | Aw | 787410-99999 Managua Intl / Augusto Cesar Sandino Intl | 2009-2024 (15 years) | NSRDB | `Managua_NI_RMY_2009-2024.epw` |
| Manaus | Brazil | Af | 823320-99999 Campo Ponta Pelada | 2010-2024 (15 years) | NSRDB | `Manaus_BR_RMY_2010-2024.epw` |
| Monterrey | Mexico | BSh | 763943-99999 General Mariano Escobedo Intl / Monterrey Intl | 2008-2024 (15 years) | NSRDB | `Monterrey_MX_RMY_2008-2024.epw` |
| Montreal | Canada | Dfb | 713710-99999 Montreal/St Hubert | 2010-2024 (15 years) | NSRDB | `Montreal_CA_RMY_2010-2024.epw` |
| Port of Spain | Trinidad and Tobago | Aw | 789700-11634 Piarco Intl Ap | 2008-2024 (15 years) | NSRDB | `Port_of_Spain_TT_RMY_2008-2024.epw` |
| Porto Alegre | Brazil | Cfa | 839710-99999 Salgado Filho | 2008-2022 (15 years) | PVGIS-SARAH3 | `Porto_Alegre_BR_RMY_2008-2022.epw` |
| Recife | Brazil | As | 828990-99999 Guararapes Gilberto Freyre Intl | 2010-2024 (15 years) | NSRDB | `Recife_BR_RMY_2010-2024.epw` |
| Rio de Janeiro | Brazil | Aw | 837460-99999 Galeao Antonio Carlos Jobim | 2008-2022 (15 years) | PVGIS-SARAH3 | `Rio_de_Janeiro_BR_RMY_2008-2022.epw` |
| Salvador | Brazil | Af | 832480-99999 Deputado Luis Eduardo Magalhaes | 2010-2024 (15 years) | NSRDB | `Salvador_BR_RMY_2010-2024.epw` |
| Tegucigalpa | Honduras | Aw | 787200-99999 Toncontin Intl | 2007-2024 (14 years) | NSRDB | `Tegucigalpa_HN_RMY_2007-2024.epw` |
| Toronto | Canada | Dfa | 712650-99999 Toronto City Centre / Billy Bishop | 2010-2024 (15 years) | NSRDB | `Toronto_CA_RMY_2010-2024.epw` |
| Vancouver | Canada | Cfb | 718920-99999 Vancouver Intl | 2010-2024 (15 years) | NSRDB | `Vancouver_CA_RMY_2010-2024.epw` |
| Córdoba | Argentina | Cwa | 873440-99999 Ambrosio L V Taravella | 2006-2022 (15 years) | PVGIS-ERA5 | `Cordoba_AR_RMY_2006-2022.epw` |

### United States (8)

Large US cities not already listed, with NSRDB solar radiation and their ASHRAE 169 climate zone.

| City | Zone | NOAA station | AMY years | Solar | File |
|---|---|---|---|---|---|
| New Orleans LA | 2A | 722315-53917 Lakefront Airport | 2009-2024 (15 years) | NSRDB | `New_Orleans_LA_RMY_2009-2024.epw` |
| San Antonio TX | 2A | 722523-12970 Stinson Minicipal Airport | 2010-2024 (15 years) | NSRDB | `San_Antonio_TX_RMY_2010-2024.epw` |
| Dallas TX | 3A | 722580-13960 Dallas Love Field Airport | 2011-2024 (14 years) | NSRDB | `Dallas_TX_RMY_2011-2024.epw` |
| San Diego CA | 3B | 722900-23188 San Diego International Airport | 2010-2024 (15 years) | NSRDB | `San_Diego_CA_RMY_2010-2024.epw` |
| Kansas City MO | 4A | 724463-13988 C.R. Wheeler Downtown Arpt | 2010-2024 (15 years) | NSRDB | `Kansas_City_MO_RMY_2010-2024.epw` |
| Philadelphia PA | 4A | 724080-13739 Philadelphia International Airport | 2010-2024 (15 years) | NSRDB | `Philadelphia_PA_RMY_2010-2024.epw` |
| St. Louis MO | 4A | 725314-03960 St Louis Downtown Airport | 2010-2024 (15 years) | NSRDB | `St_Louis_MO_RMY_2010-2024.epw` |
| Detroit MI | 5A | 725375-14822 Detroit City Airport | 2008-2024 (15 years) | NSRDB | `Detroit_MI_RMY_2008-2024.epw` |

## More US major cities (100)

Built in November 2026 with the current code of this repository (`amy_sourcing`, `tmy`, `rmy`), as in
`examples/RMY_End_to_End_Colab.ipynb`: the 100 largest US metro areas not listed above, each from its main airport
station, with NSRDB solar radiation. Candidates were screened for NOAA records covering 2010-2024 with near-hourly
reports in every year. Where a year was too incomplete to fill, the builder replaced it with an earlier one (Fort Myers,
Lakeland, Salinas); every city has 15 usable years. FRMYs have not been made for these cities.

Checks on all 100 (per-city results in the full packages, `QA_summary.csv`): 15 complete AMYs and no high-risk or
sparse year used; solar timing of the TMY and RMY within 1.2 min of solar noon; no missing solar, longwave or sky-cover
hours; relative humidity consistent with dry bulb and dew point; no dew point above dry bulb; every hourly temperature
step over 10 °C lies inside observed weather, none at an inserted block. ERA5 filled long gaps at 54 stations, at most
377 hours of dry-bulb temperature over 15 years (Tucson).

| City | NOAA station | AMY years | Solar | Peak heat / cold year | File |
|---|---|---|---|---|---|
| Birmingham AL | 722280-13876 Birmingham International Airport | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Birmingham_AL_RMY_2010-2024.epw` |
| Huntsville AL | 723230-03856 Huntsville Intl/C.T.Jones Field Airport | 2010-2024 (15 years) | NSRDB | 2010 / 2010 | `Huntsville_AL_RMY_2010-2024.epw` |
| Mobile AL | 722230-13894 Mobile Regional Airport | 2010-2024 (15 years) | NSRDB | 2023 / 2010 | `Mobile_AL_RMY_2010-2024.epw` |
| Montgomery AL | 722260-13895 Montgomery Rgnl (Dannelly Fd) Ap | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Montgomery_AL_RMY_2010-2024.epw` |
| Fayetteville AR | 723436-53922 Nw Arkansas Regional Arpt | 2010-2024 (15 years) | NSRDB | 2011 / 2014 | `Fayetteville_AR_RMY_2010-2024.epw` |
| Little Rock AR | 723403-13963 Adams Field Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Little_Rock_AR_RMY_2010-2024.epw` |
| Tucson AZ | 722740-23160 Tucson International Airport | 2010-2024 (15 years) | NSRDB | 2023 / 2013 | `Tucson_AZ_RMY_2010-2024.epw` |
| Bakersfield CA | 723840-23155 Meadows Field Airport | 2010-2024 (15 years) | NSRDB | 2024 / 2013 | `Bakersfield_CA_RMY_2010-2024.epw` |
| Fresno CA | 723890-93193 Fresno Yosemite International Airport | 2010-2024 (15 years) | NSRDB | 2024 / 2013 | `Fresno_CA_RMY_2010-2024.epw` |
| Modesto CA | 724926-23258 Mdsto Cty-Co H Sham Fd Apt | 2010-2024 (15 years) | NSRDB | 2017 / 2013 | `Modesto_CA_RMY_2010-2024.epw` |
| Oxnard CA | 723927-93110 Oxnard Airport | 2010-2024 (15 years) | NSRDB | 2017 / 2013 | `Oxnard_CA_RMY_2010-2024.epw` |
| Riverside-San Bernardino CA | 747040-03102 Ontario International Arpt | 2010-2024 (15 years) | NSRDB | 2016 / 2011 | `Riverside_San_Bernardino_CA_RMY_2010-2024.epw` |
| Salinas CA | 725930-23233 Salinas Municipal Airport | 2009-2024 (15 years) | NSRDB | 2017 / 2013 | `Salinas_CA_RMY_2009-2024.epw` |
| San Jose CA | 724945-23293 N Y. Mineta Sn Jo Intl Apt | 2010-2024 (15 years) | NSRDB | 2017 / 2013 | `San_Jose_CA_RMY_2010-2024.epw` |
| Santa Rosa CA | 724957-23213 Sonoma County Airport | 2010-2024 (15 years) | NSRDB | 2020 / 2013 | `Santa_Rosa_CA_RMY_2010-2024.epw` |
| Stockton CA | 724920-23237 Stockton Metropolitan Airport | 2010-2024 (15 years) | NSRDB | 2024 / 2013 | `Stockton_CA_RMY_2010-2024.epw` |
| Colorado Springs CO | 724660-93037 City Of Colorado Springs Municipal Ap | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Colorado_Springs_CO_RMY_2010-2024.epw` |
| Bridgeport CT | 725040-94702 Igor I Sikorsky Memorial Airport | 2010-2024 (15 years) | NSRDB | 2010 / 2015 | `Bridgeport_CT_RMY_2010-2024.epw` |
| Hartford CT | 725080-14740 Bradley International Airport | 2010-2024 (15 years) | NSRDB | 2020 / 2015 | `Hartford_CT_RMY_2010-2024.epw` |
| New Haven CT | 725045-14758 Tweed-New Haven Airport | 2010-2024 (15 years) | NSRDB | 2010 / 2015 | `New_Haven_CT_RMY_2010-2024.epw` |
| Washington DC | 724050-13743 Ronald Reagan Washington Natl Ap | 2010-2024 (15 years) | NSRDB | 2012 / 2015 | `Washington_DC_RMY_2010-2024.epw` |
| Daytona Beach FL | 747870-12834 Daytona Beach International Airport | 2010-2024 (15 years) | NSRDB | 2016 / 2010 | `Daytona_Beach_FL_RMY_2010-2024.epw` |
| Fort Myers FL | 722108-12894 Sw Florida Intn Airport | 2009-2023 (15 years) | NSRDB | 2019 / 2010 | `Fort_Myers_FL_RMY_2009-2023.epw` |
| Gainesville FL | 747560-12816 Gainesville Regional Airport | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Gainesville_FL_RMY_2010-2024.epw` |
| Jacksonville FL | 722060-13889 Jacksonville International Airport | 2010-2024 (15 years) | NSRDB | 2016 / 2010 | `Jacksonville_FL_RMY_2010-2024.epw` |
| Lakeland FL | 722119-12883 Lakeland Linder Regional Airport | 2008-2024 (15 years) | NSRDB | 2011 / 2018 | `Lakeland_FL_RMY_2008-2024.epw` |
| Melbourne FL | 722040-12838 Melbourne Intl Ap | 2010-2024 (15 years) | NSRDB | 2023 / 2010 | `Melbourne_FL_RMY_2010-2024.epw` |
| Orlando FL | 722050-12815 Orlando International Airport | 2010-2024 (15 years) | NSRDB | 2022 / 2010 | `Orlando_FL_RMY_2010-2024.epw` |
| Pensacola FL | 722223-13899 Pensacola Regional Airport | 2010-2024 (15 years) | NSRDB | 2023 / 2010 | `Pensacola_FL_RMY_2010-2024.epw` |
| Sarasota FL | 722115-12871 Sarasota/Bradenton Intl Ap | 2010-2024 (15 years) | NSRDB | 2023 / 2010 | `Sarasota_FL_RMY_2010-2024.epw` |
| Tampa FL | 722110-12842 Tampa International Airport | 2010-2024 (15 years) | NSRDB | 2023 / 2010 | `Tampa_FL_RMY_2010-2024.epw` |
| Augusta GA | 722180-03820 Augusta Regional At Bush Field Ap | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Augusta_GA_RMY_2010-2024.epw` |
| Savannah GA | 722070-03822 Savannah/Hilton Head Intl Airport | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Savannah_GA_RMY_2010-2024.epw` |
| Peoria IL | 725320-14842 Greater Peoria Regional Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Peoria_IL_RMY_2010-2024.epw` |
| Rockford IL | 725430-94822 Greater Rockford Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Rockford_IL_RMY_2010-2024.epw` |
| Fort Wayne IN | 725330-14827 Fort Wayne International Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Fort_Wayne_IN_RMY_2010-2024.epw` |
| Wichita KS | 724500-03928 Wichita Eisenhower National | 2010-2024 (15 years) | NSRDB | 2011 / 2014 | `Wichita_KS_RMY_2010-2024.epw` |
| Lexington KY | 724220-93820 Blue Grass Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Lexington_KY_RMY_2010-2024.epw` |
| Louisville KY | 724230-93821 Louisville Intl-Standiford Field Ap | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Louisville_KY_RMY_2010-2024.epw` |
| Lafayette LA | 722405-13976 Lafayette Regional Airport | 2010-2024 (15 years) | NSRDB | 2023 / 2010 | `Lafayette_LA_RMY_2010-2024.epw` |
| Shreveport LA | 722480-13957 Shreveport Regional Airport | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Shreveport_LA_RMY_2010-2024.epw` |
| Worcester MA | 725100-94746 Worcester Regional Airport | 2010-2024 (15 years) | NSRDB | 2022 / 2015 | `Worcester_MA_RMY_2010-2024.epw` |
| Baltimore MD | 724060-93721 Baltimore-Washington Intl Airport | 2010-2024 (15 years) | NSRDB | 2010 / 2015 | `Baltimore_MD_RMY_2010-2024.epw` |
| Portland ME | 726060-14764 Portland International Jetport Ap | 2010-2024 (15 years) | NSRDB | 2020 / 2015 | `Portland_ME_RMY_2010-2024.epw` |
| Grand Rapids MI | 726350-94860 Gerald R Ford International Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Grand_Rapids_MI_RMY_2010-2024.epw` |
| Lansing MI | 725390-14836 Capital City Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Lansing_MI_RMY_2010-2024.epw` |
| Springfield MO | 724400-13995 Springfield-Branson Regional Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Springfield_MO_RMY_2010-2024.epw` |
| Jackson MS | 722350-03940 Jackson International Airport | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Jackson_MS_RMY_2010-2024.epw` |
| Billings MT | 726770-24033 Billings Logan International Airport | 2010-2024 (15 years) | NSRDB | 2021 / 2022 | `Billings_MT_RMY_2010-2024.epw` |
| Great Falls MT | 727750-24143 Great Falls International Airport | 2010-2024 (15 years) | NSRDB | 2021 / 2019 | `Great_Falls_MT_RMY_2010-2024.epw` |
| Asheville NC | 723150-03812 Asheville Regional Airport | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Asheville_NC_RMY_2010-2024.epw` |
| Charlotte NC | 723140-13881 Charlotte/Douglas International Ap | 2010-2024 (15 years) | NSRDB | 2015 / 2010 | `Charlotte_NC_RMY_2010-2024.epw` |
| Greensboro NC | 723170-13723 Piedmont Triad International Airport | 2010-2024 (15 years) | NSRDB | 2010 / 2010 | `Greensboro_NC_RMY_2010-2024.epw` |
| Raleigh NC | 723060-13722 Raleigh-Durham International Ap | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Raleigh_NC_RMY_2010-2024.epw` |
| Wilmington NC | 723020-13748 Wilmington International Airport | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Wilmington_NC_RMY_2010-2024.epw` |
| Winston-Salem NC | 723193-93807 Smith Reynolds Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2010 | `Winston_Salem_NC_RMY_2010-2024.epw` |
| Fargo ND | 727530-14914 Hector International Airport | 2010-2024 (15 years) | NSRDB | 2021 / 2022 | `Fargo_ND_RMY_2010-2024.epw` |
| Lincoln NE | 725510-14939 Lincoln Municipal Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Lincoln_NE_RMY_2010-2024.epw` |
| Omaha NE | 725500-14942 Eppley Airfield Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Omaha_NE_RMY_2010-2024.epw` |
| Reno NV | 724880-23185 Reno/Tahoe International Airport | 2010-2024 (15 years) | NSRDB | 2024 / 2013 | `Reno_NV_RMY_2010-2024.epw` |
| Buffalo NY | 725280-14733 Buffalo Niagara International Airpor | 2010-2024 (15 years) | NSRDB | 2020 / 2015 | `Buffalo_NY_RMY_2010-2024.epw` |
| Rochester NY | 725290-14768 Greater Rochester International Ap | 2010-2024 (15 years) | NSRDB | 2016 / 2015 | `Rochester_NY_RMY_2010-2024.epw` |
| Syracuse NY | 725190-14771 Syracuse Hancock International Ap | 2010-2024 (15 years) | NSRDB | 2012 / 2015 | `Syracuse_NY_RMY_2010-2024.epw` |
| Akron OH | 725210-14895 Akron-Canton Regional Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Akron_OH_RMY_2010-2024.epw` |
| Cincinnati OH | 724210-93814 Cincinnati/Northern Kentucky Intl Ap | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Cincinnati_OH_RMY_2010-2024.epw` |
| Cleveland OH | 725240-14820 Cleveland-Hopkins International Ap | 2010-2024 (15 years) | NSRDB | 2012 / 2015 | `Cleveland_OH_RMY_2010-2024.epw` |
| Dayton OH | 724290-93815 J.M.Cox Dayton International Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Dayton_OH_RMY_2010-2024.epw` |
| Toledo OH | 725360-94830 Toledo Express Airport | 2010-2024 (15 years) | NSRDB | 2020 / 2014 | `Toledo_OH_RMY_2010-2024.epw` |
| Tulsa OK | 723560-13968 Tulsa International Airport | 2010-2024 (15 years) | NSRDB | 2011 / 2014 | `Tulsa_OK_RMY_2010-2024.epw` |
| Eugene OR | 726930-24221 Mahlon Sweet Field Airport | 2010-2024 (15 years) | NSRDB | 2021 / 2013 | `Eugene_OR_RMY_2010-2024.epw` |
| Medford OR | 725970-24225 Rogue Valley Intl-Medford Airport | 2010-2024 (15 years) | NSRDB | 2021 / 2013 | `Medford_OR_RMY_2010-2024.epw` |
| Allentown PA | 725170-14737 Lehigh Valley International Airport | 2010-2024 (15 years) | NSRDB | 2016 / 2015 | `Allentown_PA_RMY_2010-2024.epw` |
| Harrisburg PA | 723990-14711 Harrisburg International Airport | 2010-2024 (15 years) | NSRDB | 2020 / 2015 | `Harrisburg_PA_RMY_2010-2024.epw` |
| Lancaster PA | 725116-54737 Lancaster Airport | 2010-2024 (15 years) | NSRDB | 2024 / 2014 | `Lancaster_PA_RMY_2010-2024.epw` |
| Pittsburgh PA | 725200-94823 Pittsburgh International Airport | 2010-2024 (15 years) | NSRDB | 2024 / 2014 | `Pittsburgh_PA_RMY_2010-2024.epw` |
| Scranton PA | 725130-14777 Wilkes-Barre/Scranton Intl Airport | 2010-2024 (15 years) | NSRDB | 2020 / 2014 | `Scranton_PA_RMY_2010-2024.epw` |
| Providence RI | 725070-14765 Theodore F Green State Airport | 2010-2024 (15 years) | NSRDB | 2022 / 2015 | `Providence_RI_RMY_2010-2024.epw` |
| Charleston SC | 722080-13880 Charleston Afb/International Airport | 2010-2024 (15 years) | NSRDB | 2016 / 2010 | `Charleston_SC_RMY_2010-2024.epw` |
| Columbia SC | 723100-13883 Columbia Metropolitan Airport | 2010-2024 (15 years) | NSRDB | 2016 / 2010 | `Columbia_SC_RMY_2010-2024.epw` |
| Greenville SC | 723120-03870 Greenville-Spartanburg Intl Airport | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Greenville_SC_RMY_2010-2024.epw` |
| Sioux Falls SD | 726510-14944 Joe Foss Field Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Sioux_Falls_SD_RMY_2010-2024.epw` |
| Chattanooga TN | 723240-13882 Lovell Field Airport | 2010-2024 (15 years) | NSRDB | 2016 / 2010 | `Chattanooga_TN_RMY_2010-2024.epw` |
| Knoxville TN | 723260-13891 Mc Ghee Tyson Airport | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Knoxville_TN_RMY_2010-2024.epw` |
| Memphis TN | 723340-13893 Memphis International Airport | 2010-2024 (15 years) | NSRDB | 2022 / 2014 | `Memphis_TN_RMY_2010-2024.epw` |
| Amarillo TX | 723630-23047 Amarillo Rick Husband Intl Airport | 2010-2024 (15 years) | NSRDB | 2011 / 2011 | `Amarillo_TX_RMY_2010-2024.epw` |
| Brownsville TX | 722500-12919 Brownsville/S Padre Island Intl Ap | 2010-2024 (15 years) | NSRDB | 2023 / 2014 | `Brownsville_TX_RMY_2010-2024.epw` |
| Corpus Christi TX | 722510-12924 Corpus Christi International Airport | 2010-2024 (15 years) | NSRDB | 2023 / 2022 | `Corpus_Christi_TX_RMY_2010-2024.epw` |
| El Paso TX | 722700-23044 El Paso International Airport | 2010-2024 (15 years) | NSRDB | 2023 / 2011 | `El_Paso_TX_RMY_2010-2024.epw` |
| Laredo TX | 722520-12907 Laredo International Airport | 2010-2024 (15 years) | NSRDB | 2023 / 2022 | `Laredo_TX_RMY_2010-2024.epw` |
| Lubbock TX | 722670-23042 Lubbock International Airport | 2010-2024 (15 years) | NSRDB | 2011 / 2022 | `Lubbock_TX_RMY_2010-2024.epw` |
| McAllen TX | 722506-12959 Mc Allen Miller Intl Arpt | 2010-2024 (15 years) | NSRDB | 2023 / 2022 | `McAllen_TX_RMY_2010-2024.epw` |
| Midland TX | 722650-23023 Midland International Airport | 2010-2024 (15 years) | NSRDB | 2023 / 2011 | `Midland_TX_RMY_2010-2024.epw` |
| Waco TX | 722560-13959 Waco Regional Airport | 2010-2024 (15 years) | NSRDB | 2011 / 2022 | `Waco_TX_RMY_2010-2024.epw` |
| Roanoke VA | 724110-13741 Roanoke Regional/Woodrum Field Ap | 2010-2024 (15 years) | NSRDB | 2024 / 2014 | `Roanoke_VA_RMY_2010-2024.epw` |
| Virginia Beach-Norfolk VA | 723080-13737 Norfolk International Airport | 2010-2024 (15 years) | NSRDB | 2020 / 2010 | `Virginia_Beach_Norfolk_VA_RMY_2010-2024.epw` |
| Burlington VT | 726170-14742 Burlington International Airport | 2010-2024 (15 years) | NSRDB | 2020 / 2015 | `Burlington_VT_RMY_2010-2024.epw` |
| Spokane WA | 727850-24157 Spokane International Airport | 2010-2024 (15 years) | NSRDB | 2021 / 2017 | `Spokane_WA_RMY_2010-2024.epw` |
| Green Bay WI | 726450-14898 Austin Straubel International Ap | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Green_Bay_WI_RMY_2010-2024.epw` |
| Milwaukee WI | 726400-14839 General Mitchell International Ap | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Milwaukee_WI_RMY_2010-2024.epw` |
| Charleston WV | 724140-13866 Yeager Airport | 2010-2024 (15 years) | NSRDB | 2024 / 2014 | `Charleston_WV_RMY_2010-2024.epw` |
## More US cities (184)

Built in November 2026 with the current code of this repository (`amy_sourcing`, `tmy`, `rmy`), as in
`examples/RMY_End_to_End_Colab.ipynb`: the most populous US cities not listed above (GeoNames populations, down to
71,970), each from the nearest NOAA station within 25 km that no other city here uses, with NSRDB solar radiation.
Candidates were screened for NOAA records covering 2010-2024 with near-hourly reports in every year. Cities were built
in population order (210 in all) and the 184 most populous that passed every check were kept. Left out: Chula Vista
CA, Arlington VA, Rancho Cucamonga CA, Killeen TX, Roseville CA, Chico CA, Round Rock TX, North Charleston SC, Daly
City CA, Wichita Falls TX, Edinburg TX, Cranston RI, Springdale AR, Auburn WA, Brick NJ, Missouri City TX, Jonesboro
AR and Temple TX (fewer than 15 usable years); Riverside CA, St. Petersburg FL, Oceanside CA, Fort Collins CO,
Hollywood FL, Bellevue WA, Sterling Heights MI and Troy MI (single-hour dry-bulb readings 11 to 28 °C away from the
hours around them, e.g. -35.8 °C at Sterling Heights in December, which the AMY builder keeps as observed). Virginia
Beach, Norfolk and San Bernardino use their own stations (Oceana NAS, Norfolk NAS, March ARB), not those of the
metro-area files above. Where a year was too incomplete to fill, the builder replaced it with an earlier one (39
cities, e.g. New York City, Central Park, 2005-2024); every city has 15 usable years. FRMYs have not been made for
these cities.

Checks on all 184 (per-city results in the full packages, `QA_summary.csv`): 15 complete AMYs and no high-risk year
used (one sparse year each at Elizabeth NJ, Appleton WI and Waukesha WI, kept out of event detection and TMY
selection); solar timing of the TMY and RMY within 1.7 min of solar noon; no missing solar, longwave or sky-cover
hours; relative humidity consistent with dry bulb and dew point; no dew point above dry bulb; calm hours with
direction 0; no hourly dry-bulb value more than 10 °C from its 9-hour running median except two fronts (Edmond OK, 1
January 2022; Kenosha WI, a lake-breeze front in April 2014). ERA5 filled long gaps at 152 stations, at most 1,714
hours of dry-bulb temperature over 15 years (Bend OR).

| City | NOAA station | AMY years | Solar | Peak heat / cold year | File |
|---|---|---|---|---|---|
| Tuscaloosa AL | 722286-93806 Tuscaloosa Municipal Arpt | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Tuscaloosa_AL_RMY_2010-2024.epw` |
| Fort Smith AR | 723440-13964 Fort Smith Regional Airport | 2010-2024 (15 years) | NSRDB | 2011 / 2014 | `Fort_Smith_AR_RMY_2010-2024.epw` |
| Glendale AZ | 722785-23111 Luke Afb Airport | 2009-2024 (15 years) | NSRDB | 2023 / 2011 | `Glendale_AZ_RMY_2009-2024.epw` |
| Mesa AZ | 722786-23104 Williams Gateway Airport | 2009-2024 (15 years) | NSRDB | 2020 / 2013 | `Mesa_AZ_RMY_2009-2024.epw` |
| Peoria AZ | 722784-03184 Phoenix Deer Valley Arpt | 2010-2024 (15 years) | NSRDB | 2023 / 2013 | `Peoria_AZ_RMY_2010-2024.epw` |
| Scottsdale AZ | 722789-03192 Scottsdale Airport | 2010-2024 (15 years) | NSRDB | 2020 / 2013 | `Scottsdale_AZ_RMY_2010-2024.epw` |
| Yuma AZ | 740035-03145 Yuma Mcas | 2010-2024 (15 years) | NSRDB | 2023 / 2011 | `Yuma_AZ_RMY_2010-2024.epw` |
| Anaheim CA | 722976-03166 Fullerton Municipal Arpt | 2010-2024 (15 years) | NSRDB | 2012 / 2011 | `Anaheim_CA_RMY_2010-2024.epw` |
| Carlsbad CA | 722926-03154 Marine Corps Air Station | 2007-2024 (15 years) | NSRDB | 2020 / 2013 | `Carlsbad_CA_RMY_2007-2024.epw` |
| El Cajon CA | 722903-03131 Montgomery Field Airport | 2010-2024 (15 years) | NSRDB | 2020 / 2013 | `El_Cajon_CA_RMY_2010-2024.epw` |
| Escondido CA | 722927-03177 Mcclellan-Palomar Airport | 2009-2024 (15 years) | NSRDB | 2022 / 2013 | `Escondido_CA_RMY_2009-2024.epw` |
| Fairfield CA | 745160-23202 Travis Air Force Base | 2010-2024 (15 years) | NSRDB | 2024 / 2013 | `Fairfield_CA_RMY_2010-2024.epw` |
| Fontana CA | 722899-03179 Chino Airport | 2010-2024 (15 years) | NSRDB | 2020 / 2013 | `Fontana_CA_RMY_2010-2024.epw` |
| Fremont CA | 724927-23285 Livermore Municipal Arpt | 2010-2024 (15 years) | NSRDB | 2024 / 2013 | `Fremont_CA_RMY_2010-2024.epw` |
| Glendale CA | 722880-23152 Burbank-Glendale-Pasa Arpt | 2010-2024 (15 years) | NSRDB | 2016 / 2011 | `Glendale_CA_RMY_2010-2024.epw` |
| Huntington Beach CA | 722975-53141 Los Alamitos Aaf Airport | 2009-2024 (15 years) | NSRDB | 2016 / 2013 | `Huntington_Beach_CA_RMY_2009-2024.epw` |
| Indio CA | 747187-03104 Desert Resorts Rgnl Arpt | 2009-2024 (15 years) | NSRDB | 2019 / 2013 | `Indio_CA_RMY_2009-2024.epw` |
| Lancaster CA | 723816-03159 General William J. Fox Airfield Airport | 2010-2024 (15 years) | NSRDB | 2021 / 2013 | `Lancaster_CA_RMY_2010-2024.epw` |
| Long Beach CA | 722970-23129 Long Beach / Daugherty Field / Airport | 2010-2024 (15 years) | NSRDB | 2015 / 2013 | `Long_Beach_CA_RMY_2010-2024.epw` |
| Merced CA | 724815-23257 Mrcd Muni/Macready Fld Apt | 2010-2024 (15 years) | NSRDB | 2024 / 2013 | `Merced_CA_RMY_2010-2024.epw` |
| Oakland CA | 724930-23230 Metro Oakland Intl Airport | 2010-2024 (15 years) | NSRDB | 2020 / 2013 | `Oakland_CA_RMY_2010-2024.epw` |
| Palmdale CA | 723820-23182 Pdle Prodn Flt/Tst Af Plt | 2010-2024 (15 years) | NSRDB | 2024 / 2013 | `Palmdale_CA_RMY_2010-2024.epw` |
| Redding CA | 725920-24257 Redding Municipal Airport | 2010-2024 (15 years) | NSRDB | 2024 / 2013 | `Redding_CA_RMY_2010-2024.epw` |
| San Bernardino CA | 722860-23119 March Air Reserve Base | 2010-2024 (15 years) | NSRDB | 2024 / 2013 | `San_Bernardino_CA_RMY_2010-2024.epw` |
| Santa Ana CA | 722977-93184 J. Wayne Apt-Orange Co Apt | 2010-2024 (15 years) | NSRDB | 2020 / 2013 | `Santa_Ana_CA_RMY_2010-2024.epw` |
| Santa Barbara CA | 723925-23190 Santa Barbara Municipal Airport | 2010-2024 (15 years) | NSRDB | 2017 / 2013 | `Santa_Barbara_CA_RMY_2010-2024.epw` |
| Santa Clarita CA | 722886-23130 Van Nuys Airport | 2010-2024 (15 years) | NSRDB | 2023 / 2013 | `Santa_Clarita_CA_RMY_2010-2024.epw` |
| Santa Maria CA | 723940-23273 Santa Maria Pub/Capt G A Hancock Ap | 2010-2024 (15 years) | NSRDB | 2020 / 2013 | `Santa_Maria_CA_RMY_2010-2024.epw` |
| Thousand Oaks CA | 723926-23136 Camarillo Airport | 2010-2024 (15 years) | NSRDB | 2020 / 2013 | `Thousand_Oaks_CA_RMY_2010-2024.epw` |
| Torrance CA | 722885-93197 Santa Monica Muni Airport | 2010-2024 (15 years) | NSRDB | 2017 / 2011 | `Torrance_CA_RMY_2010-2024.epw` |
| Vacaville CA | 724828-93241 Nut Tree Airport | 2010-2024 (15 years) | NSRDB | 2017 / 2013 | `Vacaville_CA_RMY_2010-2024.epw` |
| Vallejo CA | 724955-93227 Napa County Airport | 2010-2024 (15 years) | NSRDB | 2020 / 2013 | `Vallejo_CA_RMY_2010-2024.epw` |
| Ventura CA | 723910-93111 Point Mugu | 2010-2024 (15 years) | NSRDB | 2017 / 2011 | `Ventura_CA_RMY_2010-2024.epw` |
| Visalia CA | 723896-93144 Visalia Municipal Airport | 2008-2024 (15 years) | NSRDB | 2024 / 2013 | `Visalia_CA_RMY_2008-2024.epw` |
| Aurora CO | 724695-23036 Buckley Air Force Base | 2008-2024 (15 years) | NSRDB | 2012 / 2014 | `Aurora_CO_RMY_2008-2024.epw` |
| Centennial CO | 724666-93067 Centennial Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Centennial_CO_RMY_2010-2024.epw` |
| Greeley CO | 724768-24051 Greeley-Weld County Arpt | 2007-2024 (15 years) | NSRDB | 2012 / 2007 | `Greeley_CO_RMY_2007-2024.epw` |
| Lakewood CO | 724699-03065 Atct Rocky Mountain Metro | 2008-2024 (15 years) | NSRDB | 2012 / 2014 | `Lakewood_CO_RMY_2008-2024.epw` |
| Pueblo CO | 724640-93058 Pueblo Memorial Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2011 | `Pueblo_CO_RMY_2010-2024.epw` |
| Danbury CT | 725086-54734 Danbury Municipal Airport | 2010-2024 (15 years) | NSRDB | 2022 / 2015 | `Danbury_CT_RMY_2010-2024.epw` |
| New Britain CT | 725087-14752 Hartford-Brainard Airport | 2010-2024 (15 years) | NSRDB | 2016 / 2015 | `New_Britain_CT_RMY_2010-2024.epw` |
| Waterbury CT | 725029-64707 Waterbury-Oxford Airport | 2008-2024 (15 years) | NSRDB | 2021 / 2015 | `Waterbury_CT_RMY_2008-2024.epw` |
| Cape Coral FL | 722106-12835 Page Field Airport | 2010-2024 (15 years) | NSRDB | 2010 / 2010 | `Cape_Coral_FL_RMY_2010-2024.epw` |
| Clearwater FL | 722116-12873 St Pete-Clwtr Intl Airport | 2010-2024 (15 years) | NSRDB | 2023 / 2010 | `Clearwater_FL_RMY_2010-2024.epw` |
| Coral Springs FL | 722049-92805 Pompano Beach Airpark Arpt | 2009-2024 (15 years) | NSRDB | 2023 / 2010 | `Coral_Springs_FL_RMY_2009-2024.epw` |
| Doral FL | 722029-12888 Kendall-Tamiami Exec Arpt | 2010-2024 (15 years) | NSRDB | 2023 / 2010 | `Doral_FL_RMY_2010-2024.epw` |
| Fort Lauderdale FL | 747830-12849 Ft Laud/Hollywood Intl Apt | 2010-2024 (15 years) | NSRDB | 2023 / 2010 | `Fort_Lauderdale_FL_RMY_2010-2024.epw` |
| Hialeah FL | 722024-12882 Opa Locka Airport | 2010-2024 (15 years) | NSRDB | 2024 / 2010 | `Hialeah_FL_RMY_2010-2024.epw` |
| Homestead FL | 722026-12826 Homestead Afb Airport | 2010-2024 (15 years) | NSRDB | 2023 / 2010 | `Homestead_FL_RMY_2010-2024.epw` |
| Palm Bay FL | 747950-12867 Patrick Afb Airport | 2007-2023 (15 years) | NSRDB | 2023 / 2018 | `Palm_Bay_FL_RMY_2007-2023.epw` |
| Pembroke Pines FL | 722037-92809 North Perry Airport | 2009-2024 (15 years) | NSRDB | 2024 / 2010 | `Pembroke_Pines_FL_RMY_2009-2024.epw` |
| Port Saint Lucie FL | 722103-12895 St Lucie County Intl Arpt | 2010-2024 (15 years) | NSRDB | 2023 / 2010 | `Port_Saint_Lucie_FL_RMY_2010-2024.epw` |
| West Palm Beach FL | 722030-12844 Palm Beach International Airport | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `West_Palm_Beach_FL_RMY_2010-2024.epw` |
| Albany GA | 722160-13869 Sw Georgia Regional Arpt | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Albany_GA_RMY_2010-2024.epw` |
| Athens GA | 723110-13873 Athens/Ben Epps Airport | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Athens_GA_RMY_2010-2024.epw` |
| Columbus GA | 722255-93842 Columbus Metro Airport | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Columbus_GA_RMY_2010-2024.epw` |
| Macon GA | 722170-03813 Middle Georgia Regional Airport | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Macon_GA_RMY_2010-2024.epw` |
| Roswell GA | 722270-13864 Dobbins Air Reserve Base Airport | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Roswell_GA_RMY_2010-2024.epw` |
| Sandy Springs GA | 722196-53863 Dekalb-Peachtree Airport | 2010-2024 (15 years) | NSRDB | 2010 / 2010 | `Sandy_Springs_GA_RMY_2010-2024.epw` |
| South Fulton GA | 722195-03888 Fulton Co-Brown Fld Arpt | 2010-2024 (15 years) | NSRDB | 2010 / 2010 | `South_Fulton_GA_RMY_2010-2024.epw` |
| Cedar Rapids IA | 725450-14990 Eastern Iowa Regional Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Cedar_Rapids_IA_RMY_2010-2024.epw` |
| Davenport IA | 725440-14923 Quad City International Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Davenport_IA_RMY_2010-2024.epw` |
| Iowa City IA | 725462-14937 Iowa City Municipal Arpt | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Iowa_City_IA_RMY_2010-2024.epw` |
| Sioux City IA | 725570-14943 Sioux Gateway/Col Bud Day Field Ap | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Sioux_City_IA_RMY_2010-2024.epw` |
| Arlington Heights IL | 744665-04838 Palwaukee Municipal Arpt | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Arlington_Heights_IL_RMY_2010-2024.epw` |
| Aurora IL | 744655-04808 Aurora Municipal Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Aurora_IL_RMY_2010-2024.epw` |
| Bloomington IL | 724397-54831 Central Illinois Regional Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Bloomington_IL_RMY_2010-2024.epw` |
| Bolingbrook IL | 725348-04831 Lewis University Airport | 2009-2024 (15 years) | NSRDB | 2012 / 2014 | `Bolingbrook_IL_RMY_2009-2024.epw` |
| Champaign IL | 725315-94870 Universi Of Il Willard Apt | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Champaign_IL_RMY_2010-2024.epw` |
| Decatur IL | 725316-03887 Decatur Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Decatur_IL_RMY_2010-2024.epw` |
| Joliet IL | 725345-14834 Joliet Regional Airport | 2009-2024 (15 years) | NSRDB | 2012 / 2014 | `Joliet_IL_RMY_2009-2024.epw` |
| Naperville IL | 725305-94892 Dupage Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Naperville_IL_RMY_2010-2024.epw` |
| Springfield IL | 724390-93822 Abraham Lincoln Capital Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Springfield_IL_RMY_2010-2024.epw` |
| Waukegan IL | 725347-14880 Waukegan Regional Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Waukegan_IL_RMY_2010-2024.epw` |
| Bloomington IN | 724375-03893 Monroe County Airport | 2009-2024 (15 years) | NSRDB | 2012 / 2014 | `Bloomington_IN_RMY_2009-2024.epw` |
| Carmel IN | 724384-53842 Eagle Creek Airpark Arpt | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Carmel_IN_RMY_2010-2024.epw` |
| Evansville IN | 724320-93817 Evansville Regional Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Evansville_IN_RMY_2010-2024.epw` |
| Hammond IN | 722126-04879 Lansing Municipal Ap | 2008-2024 (15 years) | NSRDB | 2012 / 2014 | `Hammond_IN_RMY_2008-2024.epw` |
| South Bend IN | 725350-14848 South Bend Regional Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `South_Bend_IN_RMY_2010-2024.epw` |
| Kansas City KS | 724460-03947 Kansas City International Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Kansas_City_KS_RMY_2010-2024.epw` |
| Lawrence KS | 724508-03997 Lawrence Municipal Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Lawrence_KS_RMY_2010-2024.epw` |
| Olathe KS | 724475-93909 New Century Aircenter Arpt | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Olathe_KS_RMY_2010-2024.epw` |
| Overland Park KS | 724468-03967 Johnson Co Executive Arpt | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Overland_Park_KS_RMY_2010-2024.epw` |
| Topeka KS | 724560-13996 Philip Billard Municipal Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Topeka_KS_RMY_2010-2024.epw` |
| Lake Charles LA | 722404-13941 Chennault International Ap | 2009-2024 (15 years) | NSRDB | 2023 / 2014 | `Lake_Charles_LA_RMY_2009-2024.epw` |
| Brockton MA | 725068-54777 Taunton Municipal Airport | 2008-2024 (15 years) | NSRDB | 2020 / 2015 | `Brockton_MA_RMY_2008-2024.epw` |
| Cambridge MA | 725059-14702 Laurence G Hanscom Fld Apt | 2010-2024 (15 years) | NSRDB | 2022 / 2015 | `Cambridge_MA_RMY_2010-2024.epw` |
| Fall River MA | 725079-14787 Newport State Airport | 2010-2024 (15 years) | NSRDB | 2018 / 2015 | `Fall_River_MA_RMY_2010-2024.epw` |
| Lowell MA | 744904-94723 Lawrence Municipal Airport | 2010-2024 (15 years) | NSRDB | 2022 / 2015 | `Lowell_MA_RMY_2010-2024.epw` |
| Lynn MA | 725088-54733 Beverly Municipal Airport | 2010-2024 (15 years) | NSRDB | 2022 / 2015 | `Lynn_MA_RMY_2010-2024.epw` |
| New Bedford MA | 725065-94726 New Bedford Rgnl Airport | 2010-2024 (15 years) | NSRDB | 2022 / 2015 | `New_Bedford_MA_RMY_2010-2024.epw` |
| Springfield MA | 744910-14703 Westover Afb/Metropolitan Airport | 2010-2024 (15 years) | NSRDB | 2010 / 2015 | `Springfield_MA_RMY_2010-2024.epw` |
| Ann Arbor MI | 725374-94889 Ann Arbor Municipal Arpt | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Ann_Arbor_MI_RMY_2010-2024.epw` |
| Dearborn MI | 725370-94847 Detroit Metro Wayne County Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Dearborn_MI_RMY_2010-2024.epw` |
| Flint MI | 726370-14826 Bishop International Airport | 2010-2024 (15 years) | NSRDB | 2016 / 2014 | `Flint_MI_RMY_2010-2024.epw` |
| Kalamazoo MI | 726357-94815 Klmazo/Btl Creek Intl Arpt | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Kalamazoo_MI_RMY_2010-2024.epw` |
| Livonia MI | 725376-14853 Willow Run Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Livonia_MI_RMY_2010-2024.epw` |
| Warren MI | 720113-54829 Oakland/Troy Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Warren_MI_RMY_2010-2024.epw` |
| Bloomington MN | 726579-94963 Flying Cloud Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Bloomington_MN_RMY_2010-2024.epw` |
| Brooklyn Park MN | 726575-94960 Crystal Airport | 2010-2024 (15 years) | NSRDB | 2021 / 2014 | `Brooklyn_Park_MN_RMY_2010-2024.epw` |
| Plymouth MN | 726577-94974 Anoka Co-Blne Ap(Jns Fd) Ap | 2009-2024 (15 years) | NSRDB | 2021 / 2014 | `Plymouth_MN_RMY_2009-2024.epw` |
| Rochester MN | 726440-14925 Rochester International Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Rochester_MN_RMY_2010-2024.epw` |
| Saint Paul MN | 726584-14927 St Paul Dwtwn Holman Fd Ap | 2010-2024 (15 years) | NSRDB | 2021 / 2014 | `Saint_Paul_MN_RMY_2010-2024.epw` |
| Independence MO | 720306-53879 Lee'S Summit Municipal Apt | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Independence_MO_RMY_2010-2024.epw` |
| O'Fallon MO | 724345-03966 Spirit Of St Louis Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `OFallon_MO_RMY_2010-2024.epw` |
| Saint Joseph MO | 724490-13993 Rosecrans Memorial Airport | 2009-2024 (15 years) | NSRDB | 2012 / 2014 | `Saint_Joseph_MO_RMY_2009-2024.epw` |
| Concord NC | 722132-63801 Concord Regional Airport | 2008-2024 (15 years) | NSRDB | 2011 / 2015 | `Concord_NC_RMY_2008-2024.epw` |
| Fayetteville NC | 723035-93740 Fayett Rgnl/Grannis Fld Ap | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Fayetteville_NC_RMY_2010-2024.epw` |
| Gastonia NC | 723147-53870 Gastonia Municipal Airport | 2010-2024 (15 years) | NSRDB | 2015 / 2010 | `Gastonia_NC_RMY_2010-2024.epw` |
| Greenville NC | 723065-13783 Pitt-Greenville Airport | 2010-2024 (15 years) | NSRDB | 2019 / 2010 | `Greenville_NC_RMY_2010-2024.epw` |
| Manchester NH | 743945-14710 Manchester Airport | 2010-2024 (15 years) | NSRDB | 2020 / 2015 | `Manchester_NH_RMY_2010-2024.epw` |
| Nashua NH | 743946-54754 Boire Field Airport | 2010-2024 (15 years) | NSRDB | 2010 / 2015 | `Nashua_NH_RMY_2010-2024.epw` |
| Camden NJ | 724085-94732 Ne Philadelphia Airport | 2010-2024 (15 years) | NSRDB | 2010 / 2015 | `Camden_NJ_RMY_2010-2024.epw` |
| Edison NJ | 722247-54785 Somerset Airport | 2010-2024 (15 years) | NSRDB | 2022 / 2015 | `Edison_NJ_RMY_2010-2024.epw` |
| Elizabeth NJ | 724097-54738 Morristown Municipal Airport | 2010-2024 (15 years) | NSRDB | 2021 / 2015 | `Elizabeth_NJ_RMY_2010-2024.epw` |
| Jersey City NJ | 725025-94741 Teterboro Airport | 2010-2024 (15 years) | NSRDB | 2010 / 2015 | `Jersey_City_NJ_RMY_2010-2024.epw` |
| Newark NJ | 725020-14734 Newark Liberty International Ap | 2010-2024 (15 years) | NSRDB | 2010 / 2015 | `Newark_NJ_RMY_2010-2024.epw` |
| Paterson NJ | 724094-54743 Essex County Airport | 2010-2024 (15 years) | NSRDB | 2021 / 2015 | `Paterson_NJ_RMY_2010-2024.epw` |
| Trenton NJ | 724095-14792 Trenton Mercer Airport | 2010-2024 (15 years) | NSRDB | 2010 / 2015 | `Trenton_NJ_RMY_2010-2024.epw` |
| Las Cruces NM | 722695-93041 Las Cruces Intl Airport | 2008-2024 (15 years) | NSRDB | 2023 / 2011 | `Las_Cruces_NM_RMY_2008-2024.epw` |
| Rio Rancho NM | 723647-03034 Double Eagle Ii Airport | 2010-2024 (15 years) | NSRDB | 2023 / 2011 | `Rio_Rancho_NM_RMY_2010-2024.epw` |
| Henderson NV | 746140-23112 Nellis Afb Airport | 2010-2024 (15 years) | NSRDB | 2023 / 2011 | `Henderson_NV_RMY_2010-2024.epw` |
| North Las Vegas NV | 724846-53123 North Las Vegas Airport | 2010-2024 (15 years) | NSRDB | 2024 / 2013 | `North_Las_Vegas_NV_RMY_2010-2024.epw` |
| Amherst NY | 725287-04724 Niagara Falls Intl Airport | 2010-2024 (15 years) | NSRDB | 2016 / 2015 | `Amherst_NY_RMY_2010-2024.epw` |
| New York City NY | 725053-94728 Central Park | 2005-2024 (15 years) | NSRDB | 2010 / 2015 | `New_York_City_NY_RMY_2005-2024.epw` |
| Yonkers NY | 725037-94745 Westchester County Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2015 | `Yonkers_NY_RMY_2010-2024.epw` |
| Parma OH | 725245-04853 Cleveland Burke Lakefnt Ap | 2009-2024 (15 years) | NSRDB | 2024 / 2014 | `Parma_OH_RMY_2009-2024.epw` |
| Broken Arrow OK | 723564-53908 Richard Lloyd Jones Jr Apt | 2010-2024 (15 years) | NSRDB | 2011 / 2011 | `Broken_Arrow_OK_RMY_2010-2024.epw` |
| Edmond OK | 723544-03954 Wiley Post Airport | 2009-2024 (15 years) | NSRDB | 2011 / 2022 | `Edmond_OK_RMY_2009-2024.epw` |
| Lawton OK | 723550-13945 Henry Post Aaf Airport | 2008-2023 (15 years) | NSRDB | 2011 / 2014 | `Lawton_OK_RMY_2008-2023.epw` |
| Norman OK | 723570-03948 University Of Oklahoma Westheimer Airport | 2010-2024 (15 years) | NSRDB | 2011 / 2022 | `Norman_OK_RMY_2010-2024.epw` |
| Bend OR | 720638-00224 Bend Municipal Airport | 2010-2024 (15 years) | NSRDB | 2021 / 2013 | `Bend_OR_RMY_2010-2024.epw` |
| Gresham OR | 726985-24242 Portland-Troutdale Airport | 2010-2024 (15 years) | NSRDB | 2015 / 2013 | `Gresham_OR_RMY_2010-2024.epw` |
| Hillsboro OR | 726986-94261 Portland-Hillsboro Airport | 2010-2024 (15 years) | NSRDB | 2015 / 2013 | `Hillsboro_OR_RMY_2010-2024.epw` |
| Bethlehem PA | 720324-64753 Quakertown Airport | 2006-2023 (15 years) | NSRDB | 2016 / 2015 | `Bethlehem_PA_RMY_2006-2023.epw` |
| Erie PA | 725260-14860 Erie Intl/T. Ridge Field Airport | 2010-2024 (15 years) | NSRDB | 2018 / 2014 | `Erie_PA_RMY_2010-2024.epw` |
| Reading PA | 725103-14712 Rdng Rgnl/C A Spaatz Fd Ap | 2010-2024 (15 years) | NSRDB | 2010 / 2015 | `Reading_PA_RMY_2010-2024.epw` |
| Rapid City SD | 726625-24006 Ellsworth Air Force Base | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Rapid_City_SD_RMY_2010-2024.epw` |
| Clarksville TN | 746710-13806 Campbell Aaf Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2010 | `Clarksville_TN_RMY_2010-2024.epw` |
| Murfreesboro TN | 723273-13827 Smyrna Airport | 2010-2024 (15 years) | NSRDB | 2010 / 2010 | `Murfreesboro_TN_RMY_2010-2024.epw` |
| Abilene TX | 722660-13962 Abilene Regional Airport | 2010-2024 (15 years) | NSRDB | 2023 / 2014 | `Abilene_TX_RMY_2010-2024.epw` |
| Arlington TX | 722094-53984 Grand Prairie Municipal Airport | 2009-2024 (15 years) | NSRDB | 2011 / 2022 | `Arlington_TX_RMY_2009-2024.epw` |
| Beaumont TX | 722410-12917 Southeast Texas Regional Airport | 2010-2024 (15 years) | NSRDB | 2023 / 2010 | `Beaumont_TX_RMY_2010-2024.epw` |
| College Station TX | 747460-03904 Easterwood Field Airport | 2010-2024 (15 years) | NSRDB | 2023 / 2014 | `College_Station_TX_RMY_2010-2024.epw` |
| Denton TX | 722589-03991 Denton Municipal Airport | 2010-2024 (15 years) | NSRDB | 2023 / 2022 | `Denton_TX_RMY_2010-2024.epw` |
| Fort Worth TX | 747390-13961 Ft Worth Meacham Intl Arpt | 2009-2024 (15 years) | NSRDB | 2023 / 2022 | `Fort_Worth_TX_RMY_2009-2024.epw` |
| Garland TX | 720291-53970 Mesquite Metropolitan Arpt | 2010-2024 (15 years) | NSRDB | 2023 / 2022 | `Garland_TX_RMY_2010-2024.epw` |
| Grand Prairie TX | 722599-03971 Dallas Executive Airport | 2010-2024 (15 years) | NSRDB | 2011 / 2022 | `Grand_Prairie_TX_RMY_2010-2024.epw` |
| Irving TX | 722590-03927 Dallas/Ft Worth International Ap | 2010-2024 (15 years) | NSRDB | 2011 / 2014 | `Irving_TX_RMY_2010-2024.epw` |
| Longview TX | 722470-03901 East Texas Regional Arpt | 2010-2024 (15 years) | NSRDB | 2011 / 2022 | `Longview_TX_RMY_2010-2024.epw` |
| McKinney TX | 722541-53914 Mckinney Municipal Arpt | 2010-2024 (15 years) | NSRDB | 2011 / 2011 | `McKinney_TX_RMY_2010-2024.epw` |
| Mesquite TX | 722143-53975 Lancaster Airport | 2009-2024 (15 years) | NSRDB | 2011 / 2014 | `Mesquite_TX_RMY_2009-2024.epw` |
| Odessa TX | 722648-03031 Odessa-Schlemeyer Fld Arpt | 2008-2023 (15 years) | NSRDB | 2023 / 2011 | `Odessa_TX_RMY_2008-2023.epw` |
| Pasadena TX | 722440-12918 William P. Hobby Airport | 2010-2024 (15 years) | NSRDB | 2023 / 2010 | `Pasadena_TX_RMY_2010-2024.epw` |
| Pearland TX | 722427-12975 Clover Field Airport | 2010-2024 (15 years) | NSRDB | 2023 / 2010 | `Pearland_TX_RMY_2010-2024.epw` |
| Pharr TX | 722159-12980 Mid Valley Airport | 2008-2023 (15 years) | NSRDB | 2009 / 2022 | `Pharr_TX_RMY_2008-2023.epw` |
| Plano TX | 722598-03970 Addison Airport | 2009-2024 (15 years) | NSRDB | 2011 / 2014 | `Plano_TX_RMY_2009-2024.epw` |
| San Angelo TX | 722630-23034 San Angelo Regional/Maths Field Ap | 2010-2024 (15 years) | NSRDB | 2023 / 2022 | `San_Angelo_TX_RMY_2010-2024.epw` |
| Sugar Land TX | 722543-12977 Sugar Land Regional Arpt | 2010-2024 (15 years) | NSRDB | 2023 / 2010 | `Sugar_Land_TX_RMY_2010-2024.epw` |
| Tyler TX | 722448-13972 Tyler Pounds Regional Arpt | 2010-2024 (15 years) | NSRDB | 2011 / 2022 | `Tyler_TX_RMY_2010-2024.epw` |
| Layton UT | 725755-24101 Hill Afb Airport | 2010-2024 (15 years) | NSRDB | 2021 / 2013 | `Layton_UT_RMY_2010-2024.epw` |
| Ogden UT | 725750-24126 Ogden-Hinckley Airport | 2010-2024 (15 years) | NSRDB | 2024 / 2013 | `Ogden_UT_RMY_2010-2024.epw` |
| Provo UT | 725724-24174 Provo Municipal Airport | 2008-2024 (15 years) | NSRDB | 2020 / 2013 | `Provo_UT_RMY_2008-2024.epw` |
| Alexandria VA | 724037-93728 Davison Aaf Airport | 2010-2024 (15 years) | NSRDB | 2010 / 2015 | `Alexandria_VA_RMY_2010-2024.epw` |
| Chesapeake VA | 724006-03701 Chesapeake Regional Arpt | 2009-2024 (15 years) | NSRDB | 2010 / 2010 | `Chesapeake_VA_RMY_2009-2024.epw` |
| Hampton VA | 723086-93741 Nwpt News/Wimburg Intl Apt | 2010-2024 (15 years) | NSRDB | 2010 / 2022 | `Hampton_VA_RMY_2010-2024.epw` |
| Lynchburg VA | 724100-13733 Lynchburg Rgnl/Preston Glenn Fld Ap | 2010-2024 (15 years) | NSRDB | 2010 / 2010 | `Lynchburg_VA_RMY_2010-2024.epw` |
| Newport News VA | 745980-13702 Langley Afb Airport | 2010-2024 (15 years) | NSRDB | 2010 / 2015 | `Newport_News_VA_RMY_2010-2024.epw` |
| Norfolk VA | 723085-13750 Norfolk Nas | 2010-2024 (15 years) | NSRDB | 2010 / 2015 | `Norfolk_VA_RMY_2010-2024.epw` |
| Suffolk VA | 724007-03719 Suffolk Municipal Airport | 2009-2024 (15 years) | NSRDB | 2010 / 2010 | `Suffolk_VA_RMY_2009-2024.epw` |
| Virginia Beach VA | 723075-13769 Oceana Nas | 2010-2024 (15 years) | NSRDB | 2016 / 2010 | `Virginia_Beach_VA_RMY_2010-2024.epw` |
| Bellingham WA | 727976-24217 Bellingham Intl Airport | 2010-2024 (15 years) | NSRDB | 2021 / 2022 | `Bellingham_WA_RMY_2010-2024.epw` |
| Everett WA | 727937-24222 Snohomish Co (Paine Fd) Ap | 2010-2024 (15 years) | NSRDB | 2021 / 2017 | `Everett_WA_RMY_2010-2024.epw` |
| Federal Way WA | 742060-24207 Mcchord Afb Airport | 2010-2024 (15 years) | NSRDB | 2021 / 2014 | `Federal_Way_WA_RMY_2010-2024.epw` |
| Kennewick WA | 727845-24163 Tri-Cities Airport | 2010-2024 (15 years) | NSRDB | 2021 / 2017 | `Kennewick_WA_RMY_2010-2024.epw` |
| Kent WA | 727934-94248 Renton Municipal Airport | 2010-2024 (15 years) | NSRDB | 2022 / 2013 | `Kent_WA_RMY_2010-2024.epw` |
| Spokane Valley WA | 727856-94176 Felts Field Airport | 2010-2024 (15 years) | NSRDB | 2021 / 2017 | `Spokane_Valley_WA_RMY_2010-2024.epw` |
| Tacoma WA | 727938-94274 Tacoma Narrows Airport | 2010-2024 (15 years) | NSRDB | 2021 / 2022 | `Tacoma_WA_RMY_2010-2024.epw` |
| Vancouver WA | 726836-04201 Scappoose Indus Airpk Arpt | 2009-2023 (15 years) | NSRDB | 2021 / 2009 | `Vancouver_WA_RMY_2009-2023.epw` |
| Yakima WA | 727810-24243 Yakima Air Terminal/Mcalsr Field Ap | 2010-2024 (15 years) | NSRDB | 2015 / 2022 | `Yakima_WA_RMY_2010-2024.epw` |
| Appleton WI | 726457-04825 Outagamie Co Rgnl Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Appleton_WI_RMY_2010-2024.epw` |
| Kenosha WI | 726505-04845 Kenosha Regional Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Kenosha_WI_RMY_2010-2024.epw` |
| Racine WI | 726424-94818 John H Batten Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Racine_WI_RMY_2010-2024.epw` |
| Waukesha WI | 726409-04897 Waukesha County Airport | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Waukesha_WI_RMY_2010-2024.epw` |

## ASHRAE design-condition stations, batch 1 (43)

Built in December 2026 toward 1,000 US stations, each a station of the 2021 ASHRAE Handbook (Fundamentals,
Chapter 14) climatic design tables, so that the RMYs can be compared with ASHRAE design temperatures. Stations were
ranked from the 2,212 US land stations in that list, leaving out stations already published here and harbor and
offshore stations, and keeping those with at least 10 complete years of NOAA records in 2010-2024. The ranking puts
first the stations that cover the most people in large cities more than 25 km from any station here, then smaller
cities by population, then the largest gaps on the map. File names give the main city a station covers.

Built with the current code: the whole-year cold-spell rule, and events longer than 30 days inserted as their most
severe 30 days. The first 50 stations were built; 7 were left out because NOAA's records contain sensor failures
that the AMY builder does not remove: Buchanan Field CA (dry bulb and dew point reading 0.0 °C), Watsonville CA
(drift to 48-51 °C at night), New Braunfels TX (-4 °C on an April afternoon), Wichita Falls Kickapoo TX (drift to -38 °C),
Galveston TX (about 200 implausible hours), Draughon-Miller, Temple TX (50 °C at 3 am) and Chester Catawba, Rock
Hill SC (-38 °C in May). Hours far
outside a station's normal range were compared with ERA5 at the station; storms, the 2021 heat dome, Hurricane
Hilary and valley cold pools differ from ERA5 too and are kept.

| State | ASHRAE station (NOAA) | AMY years | Solar | Peak heat / cold year | File |
|---|---|---|---|---|---|
| Illinois | Chicago Midway (725340-14819) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Chicago_IL_725340_RMY_2010-2024.epw` |
| California | Sacramento Mcclellan (724836-23208) | 2012-2024 (12 years) | NSRDB | 2024 / 2013 | `Roseville_CA_RMY_2012-2024.epw` |
| Texas | Georgetown (722547-53942) | 2008-2024 (15 years) | NSRDB | 2023 / 2022 | `Round_Rock_TX_RMY_2008-2024.epw` |
| Colorado | Northern Colorado (724769-94035) | 2009-2024 (15 years) | NSRDB | 2012 / 2022 | `Fort_Collins_CO_RMY_2009-2024.epw` |
| Florida | Orlando Sanford (722057-12854) | 2010-2024 (15 years) | NSRDB | 2016 / 2010 | `Deltona_FL_RMY_2010-2024.epw` |
| California | Gnoss Field (720406-00135) | 2015-2024 (10 years) | NSRDB | 2020 / 2018 | `Petaluma_CA_RMY_2015-2024.epw` |
| Ohio | Butler County Regional (725217-53855) | 2009-2024 (15 years) | NSRDB | 2012 / 2014 | `Hamilton_OH_RMY_2009-2024.epw` |
| Indiana | Indianapolis Executive (720575-00173) | 2014-2024 (11 years) | NSRDB | 2022 / 2014 | `Fishers_IN_RMY_2014-2024.epw` |
| Texas | Ft Hood Aaf (722570-03933) | 2007-2024 (12 years) | NSRDB | 2023 / 2022 | `Killeen_TX_RMY_2007-2024.epw` |
| Idaho | Caldwell (726813-94195) | 2006-2024 (15 years) | NSRDB | 2024 / 2017 | `Nampa_ID_RMY_2006-2024.epw` |
| Maryland | Gaithersburg Montgomery (720334-93764) | 2008-2023 (11 years) | NSRDB | 2021 / 2015 | `Gaithersburg_MD_RMY_2008-2023.epw` |
| Connecticut | Meriden Markham (725027-54788) | 2010-2024 (15 years) | NSRDB | 2016 / 2015 | `Bristol_CT_RMY_2010-2024.epw` |
| Tennessee | Tri-Cities (723350-13877) | 2010-2024 (15 years) | NSRDB | 2010 / 2010 | `Johnson_City_TN_RMY_2010-2024.epw` |
| Mississippi | Gulfport-Biloxi (747570-93874) | 2010-2024 (15 years) | NSRDB | 2023 / 2010 | `Gulfport_MS_RMY_2010-2024.epw` |
| Missouri | Columbia (724450-03945) | 2009-2024 (15 years) | NSRDB | 2012 / 2010 | `Columbia_MO_RMY_2009-2024.epw` |
| Iowa | Waterloo (725480-94910) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Waterloo_IA_RMY_2010-2024.epw` |
| Oregon | Corvallis (726945-24202) | 2008-2023 (13 years) | NSRDB | 2015 / 2013 | `Corvallis_OR_RMY_2008-2023.epw` |
| North Carolina | Rocky Mount Wilson (723068-93759) | 2010-2024 (15 years) | NSRDB | 2010 / 2010 | `Rocky_Mount_NC_RMY_2010-2024.epw` |
| Ohio | Youngstown-Warren (725250-14852) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Youngstown_OH_RMY_2010-2024.epw` |
| Ohio | Beckley (724295-63888) | 2007-2024 (12 years) | NSRDB | 2024 / 2014 | `Springfield_OH_RMY_2007-2024.epw` |
| California | Palm Springs (722868-93138) | 2010-2024 (15 years) | NSRDB | 2024 / 2011 | `Cathedral_City_CA_RMY_2010-2024.epw` |
| Washington | Gray Aff (742071-24201) | 2011-2024 (14 years) | NSRDB | 2022 / 2013 | `Olympia_WA_RMY_2011-2024.epw` |
| Michigan | Mbs Intl (726379-14845) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Saginaw_MI_RMY_2010-2024.epw` |
| Colorado | Boulder (720533-00160) | 2011-2024 (14 years) | NSRDB | 2012 / 2014 | `Longmont_CO_RMY_2011-2024.epw` |
| California | El Centro Naf (722810-23199) | 2008-2024 (15 years) | NSRDB | 2024 / 2013 | `El_Centro_CA_RMY_2008-2024.epw` |
| Massachusetts | Fitchburg (725107-04780) | 2010-2024 (15 years) | NSRDB | 2016 / 2015 | `Leominster_MA_RMY_2010-2024.epw` |
| Arizona | Prescott (723723-23184) | 2010-2024 (15 years) | NSRDB | 2024 / 2013 | `Prescott_AZ_RMY_2010-2024.epw` |
| Arkansas | Drake Field (723445-93993) | 2010-2024 (15 years) | NSRDB | 2011 / 2014 | `Fayetteville_AR_723445_RMY_2010-2024.epw` |
| Florida | Orlando Executive (722053-12841) | 2010-2024 (15 years) | NSRDB | 2022 / 2010 | `Ocoee_FL_RMY_2010-2024.epw` |
| Utah | St George (724754-23186) | 2008-2024 (15 years) | NSRDB | 2024 / 2013 | `St_George_UT_RMY_2008-2024.epw` |
| Texas | Ellington Field (722436-12906) | 2006-2024 (15 years) | NSRDB | 2013 / 2022 | `Baytown_TX_RMY_2006-2024.epw` |
| Arkansas | Jonesboro (723407-03953) | 2009-2024 (15 years) | NSRDB | 2011 / 2014 | `Jonesboro_AR_RMY_2009-2024.epw` |
| Delaware | New Castle (724180-13781) | 2010-2024 (15 years) | NSRDB | 2010 / 2015 | `Wilmington_DE_RMY_2010-2024.epw` |
| Indiana | Purdue University (724386-14835) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Lafayette_IN_RMY_2010-2024.epw` |
| Indiana | Delaware County Ap (725336-94895) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Muncie_IN_RMY_2010-2024.epw` |
| Montana | Missoula (727730-24153) | 2010-2024 (15 years) | NSRDB | 2022 / 2022 | `Missoula_MT_RMY_2010-2024.epw` |
| North Carolina | New River Mcas (723096-93727) | 2010-2024 (15 years) | NSRDB | 2010 / 2010 | `Jacksonville_NC_RMY_2010-2024.epw` |
| Arizona | Flagstaff Pulliam (723750-03103) | 2010-2024 (15 years) | NSRDB | 2023 / 2013 | `Flagstaff_AZ_RMY_2010-2024.epw` |
| Alabama | Dothan (722268-13839) | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Dothan_AL_RMY_2010-2024.epw` |
| Tennessee | Mckellar-Sipes (723346-03811) | 2009-2024 (15 years) | NSRDB | 2010 / 2014 | `Jackson_TN_RMY_2009-2024.epw` |
| Wisconsin | Chippewa Valley (726435-14991) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Eau_Claire_WI_RMY_2010-2024.epw` |
| Wisconsin | Oshkosh Whittman (726456-94855) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Oshkosh_WI_RMY_2010-2024.epw` |
| Minnesota | St Cloud (726550-14926) | 2010-2024 (15 years) | NSRDB | 2021 / 2014 | `St_Cloud_MN_RMY_2010-2024.epw` |

## ASHRAE design-condition stations, batch 2 (52)

The next 57 stations of the same ranking, built the same way. Auburn University AL had only 9 complete
years and was not built. 4 were left out for sensor failures in NOAA's records: Valley, Harlingen TX
(49 °C at 3 am inside the July 2019 heat wave), Oakland County Intl, Novi MI (-5 °C on a July 2012 morning), Austin
Executive, Pflugerville TX (47-58 °C in October 2016) and Goshen, Elkhart IN (-12.8 °C on a September 2011 morning).
Each is more than 15 °C away from ERA5 at the station; no station kept here has an hour that far from ERA5.

| State | ASHRAE station (NOAA) | AMY years | Solar | Peak heat / cold year | File |
|---|---|---|---|---|---|
| California | Beale Afb (724837-93216) | 2010-2024 (15 years) | NSRDB | 2024 / 2013 | `Yuba_City_CA_RMY_2010-2024.epw` |
| Texas | Victoria (722550-12912) | 2010-2024 (15 years) | NSRDB | 2023 / 2022 | `Victoria_TX_RMY_2010-2024.epw` |
| Ohio | Lorain County Regional (725214-04849) | 2009-2023 (15 years) | NSRDB | 2010 / 2014 | `Lorain_OH_RMY_2009-2023.epw` |
| California | Madera (745046-93242) | 2010-2024 (15 years) | NSRDB | 2024 / 2013 | `Madera_CA_RMY_2010-2024.epw` |
| Texas | Conroe-North Houston Regional (722444-53902) | 2010-2024 (15 years) | NSRDB | 2023 / 2011 | `Conroe_TX_RMY_2010-2024.epw` |
| New York | Griffiss Intl (725196-64775) | 2010-2024 (15 years) | NSRDB | 2020 / 2015 | `Utica_NY_RMY_2010-2024.epw` |
| Iowa | Ames (725472-94989) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Ames_IA_RMY_2010-2024.epw` |
| Kentucky | Bowling Green (746716-93808) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Bowling_Green_KY_RMY_2010-2024.epw` |
| New Jersey | Millville (724075-13735) | 2010-2024 (15 years) | NSRDB | 2010 / 2014 | `Vineland_NJ_RMY_2010-2024.epw` |
| Indiana | Terre Haute (724373-03868) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Terre_Haute_IN_RMY_2010-2024.epw` |
| Colorado | Grand Junction (724760-23066) | 2010-2024 (15 years) | NSRDB | 2024 / 2013 | `Grand_Junction_CO_RMY_2010-2024.epw` |
| Wyoming | Casper Natrona County Intl (725690-24089) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Casper_WY_RMY_2010-2024.epw` |
| Minnesota | Lakeville Airlake (726562-04943) | 2010-2024 (15 years) | NSRDB | 2021 / 2014 | `Lakeville_MN_RMY_2010-2024.epw` |
| Kentucky | Owensboro-Daviess County Ap (724237-53803) | 2009-2024 (15 years) | NSRDB | 2012 / 2014 | `Owensboro_KY_RMY_2009-2024.epw` |
| Idaho | Idaho Falls (725785-24145) | 2009-2024 (15 years) | NSRDB | 2022 / 2022 | `Idaho_Falls_ID_RMY_2009-2024.epw` |
| Iowa | Dubuque (725470-94908) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Dubuque_IA_RMY_2010-2024.epw` |
| Florida | Ocala (722055-12861) | 2009-2024 (15 years) | NSRDB | 2016 / 2018 | `Ocala_FL_RMY_2009-2024.epw` |
| Indiana | Grissom Afb (725335-94833) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Kokomo_IN_RMY_2010-2024.epw` |
| Arizona | Buckeye (720644-00226) | 2013-2024 (11 years) | NSRDB | 2020 / 2013 | `Buckeye_AZ_RMY_2013-2024.epw` |
| California | Sacramento Intl (724839-93225) | 2010-2024 (15 years) | NSRDB | 2024 / 2013 | `Woodland_CA_RMY_2010-2024.epw` |
| Georgia | Moody Afb (747810-13857) | 2009-2023 (15 years) | NSRDB | 2011 / 2010 | `Valdosta_GA_RMY_2009-2023.epw` |
| Kansas | Manhattan (724555-03936) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Manhattan_KS_RMY_2010-2024.epw` |
| California | Porterville (723895-23149) | 2006-2024 (13 years) | NSRDB | 2021 / 2007 | `Porterville_CA_RMY_2006-2024.epw` |
| North Dakota | Grand Forks Intl (727570-14916) | 2011-2024 (14 years) | NSRDB | 2021 / 2019 | `Grand_Forks_ND_RMY_2011-2024.epw` |
| Idaho | Pocatello (725780-24156) | 2010-2024 (15 years) | NSRDB | 2013 / 2013 | `Pocatello_ID_RMY_2010-2024.epw` |
| Nevada | Carson (720549-00171) | 2011-2024 (13 years) | NSRDB | 2021 / 2013 | `Carson_City_NV_RMY_2011-2024.epw` |
| Missouri | St Charles County Ap (724347-53904) | 2008-2024 (15 years) | NSRDB | 2012 / 2014 | `Florissant_MO_RMY_2008-2024.epw` |
| Michigan | Battle Creek Kellogg (725396-14815) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Battle_Creek_MI_RMY_2010-2024.epw` |
| Wisconsin | La Crosse (726430-14920) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `La_Crosse_WI_RMY_2010-2024.epw` |
| North Carolina | Burlington Alamance (723174-93783) | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Burlington_NC_RMY_2010-2024.epw` |
| Virginia | Shenandoah Valley (724105-93760) | 2010-2024 (15 years) | NSRDB | 2010 / 2010 | `Harrisonburg_VA_RMY_2010-2024.epw` |
| Missouri | Webb City Joplin (723495-13987) | 2010-2024 (15 years) | NSRDB | 2011 / 2014 | `Joplin_MO_RMY_2010-2024.epw` |
| Oklahoma | Vance Afb (723535-13909) | 2010-2024 (15 years) | NSRDB | 2011 / 2014 | `Enid_OK_RMY_2010-2024.epw` |
| Nebraska | Central Nebraska (725520-14935) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Grand_Island_NE_RMY_2010-2024.epw` |
| Louisiana | Monroe (722486-13942) | 2010-2024 (15 years) | NSRDB | 2011 / 2014 | `Monroe_LA_RMY_2010-2024.epw` |
| West Virginia | Huntington Tri-State (724250-03860) | 2010-2024 (15 years) | NSRDB | 2024 / 2014 | `Huntington_WV_RMY_2010-2024.epw` |
| Utah | Logan-Cache (724796-94128) | 2009-2024 (15 years) | NSRDB | 2017 / 2013 | `Logan_UT_RMY_2009-2024.epw` |
| Wisconsin | Sheboygan County Ap (726425-04841) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Sheboygan_WI_RMY_2010-2024.epw` |
| New Mexico | Roswell (722680-23009) | 2010-2024 (15 years) | NSRDB | 2023 / 2011 | `Roswell_NM_RMY_2010-2024.epw` |
| Louisiana | Alexandria Esler (722487-13935) | 2010-2024 (15 years) | NSRDB | 2023 / 2010 | `Alexandria_LA_RMY_2010-2024.epw` |
| Kansas | Salina (724586-03919) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Salina_KS_RMY_2010-2024.epw` |
| Ohio | Newark-Heath (725229-04858) | 2009-2023 (15 years) | NSRDB | 2012 / 2014 | `Newark_OH_RMY_2009-2023.epw` |
| Mississippi | Hattiesburg (747590-13833) | 2010-2024 (15 years) | NSRDB | 2023 / 2010 | `Hattiesburg_MS_RMY_2010-2024.epw` |
| Oklahoma | Stillwater (723545-03965) | 2010-2024 (15 years) | NSRDB | 2011 / 2014 | `Stillwater_OK_RMY_2010-2024.epw` |
| Ohio | Mansfield Lahm (724200-14891) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Mansfield_OH_RMY_2010-2024.epw` |
| New York | Greater Binghamton (725150-04725) | 2010-2024 (15 years) | NSRDB | 2011 / 2015 | `Binghamton_NY_RMY_2010-2024.epw` |
| Idaho | Coeur D’Alene (727834-24136) | 2010-2024 (15 years) | NSRDB | 2021 / 2019 | `Coeur_d_Alene_ID_RMY_2010-2024.epw` |
| California | San Luis Obispo (722897-93206) | 2010-2024 (15 years) | NSRDB | 2020 / 2013 | `San_Luis_Obispo_CA_RMY_2010-2024.epw` |
| North Dakota | Minot Afb (727675-94011) | 2010-2024 (15 years) | NSRDB | 2021 / 2022 | `Minot_ND_RMY_2010-2024.epw` |
| Arkansas | Grider Field (723417-93988) | 2010-2024 (15 years) | NSRDB | 2011 / 2014 | `Pine_Bluff_AR_RMY_2010-2024.epw` |
| Idaho | Jerome County Ap (726816-04110) | 2010-2024 (15 years) | NSRDB | 2021 / 2013 | `Twin_Falls_ID_RMY_2010-2024.epw` |
| New Mexico | Four Corners (723658-23090) | 2010-2024 (15 years) | NSRDB | 2023 / 2013 | `Farmington_NM_RMY_2010-2024.epw` |

## ASHRAE design-condition stations, batch 3 (48)

The next 58 stations of the same ranking, built the same way. Lompoc CA, North Central State RI, Stevensville MD and
West Georgia GA had fewer than 10 complete years and were not built. 6 were left out for sensor failures in NOAA's
records, each more than 15 °C away from ERA5 at the station: Auburn, Lincoln CA (58 °C on a December night), Groton-New
London, Norwich CT (-36 °C in February, an hour after +10 °C), Los Angeles USC, San Gabriel CA (-17 °C on a July
morning), Laughlin Bullhead, Bullhead City AZ (58 °C, and hours 20 °C below ERA5), NW Florida Beaches, Panama City FL
(-6 °C on a May morning) and Frisco Mitchell, Frisco NC (-56 °C). No station kept here has an hour that far from ERA5.

| State | ASHRAE station (NOAA) | AMY years | Solar | Peak heat / cold year | File |
|---|---|---|---|---|---|
| Arizona | Sierra Vista (722730-03124) | 2010-2024 (15 years) | NSRDB | 2023 / 2013 | `Sierra_Vista_AZ_RMY_2010-2024.epw` |
| Massachusetts | Barnstable (725067-94720) | 2010-2024 (15 years) | NSRDB | 2022 / 2015 | `Barnstable_Town_MA_RMY_2010-2024.epw` |
| Virginia | Charlottesville-Albemarle (724016-93736) | 2010-2024 (15 years) | NSRDB | 2010 / 2015 | `Charlottesville_VA_RMY_2010-2024.epw` |
| Florida | Kennedy Space Center (747946-12886) | 2006-2024 (10 years) | NSRDB | 2015 / 2013 | `Titusville_FL_RMY_2006-2024.epw` |
| Massachusetts | Pittsfield (744104-14763) | 2010-2024 (15 years) | NSRDB | 2018 / 2015 | `Pittsfield_MA_RMY_2010-2024.epw` |
| Pennsylvania | York (725114-93778) | 2010-2024 (15 years) | NSRDB | 2024 / 2015 | `York_PA_RMY_2010-2024.epw` |
| Illinois | Dekalb (722075-04871) | 2008-2024 (15 years) | NSRDB | 2012 / 2014 | `DeKalb_IL_RMY_2008-2024.epw` |
| Virginia | Virginia Tech Montgomery (724113-53881) | 2010-2024 (15 years) | NSRDB | 2010 / 2015 | `Blacksburg_VA_RMY_2010-2024.epw` |
| Missouri | Jefferson City (724458-03963) | 2008-2024 (15 years) | NSRDB | 2012 / 2014 | `Jefferson_City_MO_RMY_2008-2024.epw` |
| Wisconsin | Fond Du Lac (726506-04840) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Fond_du_Lac_WI_RMY_2010-2024.epw` |
| Virginia | Danville (724106-13728) | 2010-2024 (15 years) | NSRDB | 2010 / 2010 | `Danville_VA_RMY_2010-2024.epw` |
| New Hampshire | Concord (726050-14745) | 2009-2024 (15 years) | NSRDB | 2016 / 2015 | `Concord_NH_RMY_2009-2024.epw` |
| Kansas | Hutchinson (724506-13986) | 2010-2024 (15 years) | NSRDB | 2011 / 2014 | `Hutchinson_KS_RMY_2010-2024.epw` |
| Pennsylvania | University Park (725128-54739) | 2010-2024 (15 years) | NSRDB | 2011 / 2015 | `State_College_PA_RMY_2010-2024.epw` |
| Ohio | Findlay (725366-14825) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Findlay_OH_RMY_2010-2024.epw` |
| South Carolina | Shaw Afb (747900-13849) | 2010-2024 (15 years) | NSRDB | 2015 / 2010 | `Sumter_SC_RMY_2010-2024.epw` |
| Mississippi | Meridian (722340-13865) | 2010-2024 (15 years) | NSRDB | 2016 / 2010 | `Meridian_MS_RMY_2010-2024.epw` |
| Illinois | Quincy (724430-93989) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Quincy_IL_RMY_2010-2024.epw` |
| Texas | Cleburne (720320-53981) | 2006-2022 (13 years) | NSRDB | 2011 / 2022 | `Burleson_TX_RMY_2006-2022.epw` |
| Minnesota | Mankato (726585-14954) | 2008-2023 (14 years) | NSRDB | 2012 / 2014 | `Mankato_MN_RMY_2008-2023.epw` |
| Maryland | Hagerstown (724066-93706) | 2010-2024 (15 years) | NSRDB | 2010 / 2014 | `Hagerstown_MD_RMY_2010-2024.epw` |
| North Carolina | Hickory (723010-03810) | 2010-2024 (15 years) | NSRDB | 2010 / 2010 | `Hickory_NC_RMY_2010-2024.epw` |
| Alabama | Northwest Alabama (723235-13896) | 2010-2024 (15 years) | NSRDB | 2012 / 2010 | `Florence_AL_RMY_2010-2024.epw` |
| Montana | Bozeman Yellowstone (726797-24132) | 2009-2024 (15 years) | NSRDB | 2021 / 2022 | `Bozeman_MT_RMY_2009-2024.epw` |
| Texas | Huntsville (722447-53903) | 2010-2024 (15 years) | NSRDB | 2023 / 2010 | `Huntsville_TX_RMY_2010-2024.epw` |
| New Jersey | Atlantic City Intl (724070-93730) | 2010-2024 (15 years) | NSRDB | 2010 / 2015 | `Atlantic_City_NJ_RMY_2010-2024.epw` |
| New Mexico | Cannon Afb (722686-23008) | 2010-2024 (15 years) | NSRDB | 2011 / 2022 | `Clovis_NM_RMY_2010-2024.epw` |
| South Carolina | Beaufort County Ap (720612-00203) | 2010-2024 (13 years) | NSRDB | 2011 / 2010 | `Hilton_Head_Island_SC_RMY_2010-2024.epw` |
| Ohio | Fairfield County Ap (724294-53844) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Lancaster_OH_RMY_2010-2024.epw` |
| Wisconsin | Central Wisconsin (726465-94890) | 2009-2024 (15 years) | NSRDB | 2012 / 2014 | `Wausau_WI_RMY_2009-2024.epw` |
| Texas | North Texas Regional (720287-53967) | 2010-2024 (15 years) | NSRDB | 2011 / 2014 | `Sherman_TX_RMY_2010-2024.epw` |
| Washington | Bremerton (727928-94263) | 2007-2022 (14 years) | NSRDB | 2021 / 2009 | `Bremerton_WA_RMY_2007-2022.epw` |
| Oklahoma | Muskogee-Davis (723556-93953) | 2010-2024 (15 years) | NSRDB | 2011 / 2011 | `Muskogee_OK_RMY_2010-2024.epw` |
| Missouri | Cape Girardeau (723290-03935) | 2011-2024 (14 years) | NSRDB | 2012 / 2015 | `Cape_Girardeau_MO_RMY_2011-2024.epw` |
| Ohio | Allen County Ap (724298-04850) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Lima_OH_RMY_2010-2024.epw` |
| South Carolina | Florence (723106-13744) | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Florence_SC_RMY_2010-2024.epw` |
| Arkansas | Texarkana (723418-13977) | 2010-2024 (15 years) | NSRDB | 2011 / 2014 | `Texarkana_AR_RMY_2010-2024.epw` |
| Delaware | Dover Afb (724088-13707) | 2010-2024 (15 years) | NSRDB | 2010 / 2015 | `Dover_DE_RMY_2010-2024.epw` |
| Michigan | Muskegon County Ap (726360-14840) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Muskegon_MI_RMY_2010-2024.epw` |
| Iowa | Southeast Iowa (725420-14931) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Burlington_IA_RMY_2010-2024.epw` |
| Michigan | Toledo Suburban (720275-04872) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Toledo_MI_RMY_2010-2024.epw` |
| Illinois | Galesburg (722089-94959) | 2008-2023 (15 years) | NSRDB | 2012 / 2014 | `Galesburg_IL_RMY_2008-2023.epw` |
| Kansas | Parsons Tri-City (745431-03998) | 2008-2024 (15 years) | NSRDB | 2011 / 2011 | `Parsons_KS_RMY_2008-2024.epw` |
| Illinois | Mt Vernon Outland (724335-93894) | 2006-2024 (15 years) | NSRDB | 2012 / 2015 | `Mount_Vernon_IL_RMY_2006-2024.epw` |
| Illinois | Vermilion Regional (722076-94891) | 2007-2024 (15 years) | NSRDB | 2012 / 2014 | `Danville_IL_RMY_2007-2024.epw` |
| Oregon | Aurora (726959-94281) | 2010-2024 (15 years) | NSRDB | 2021 / 2013 | `Oregon_City_OR_RMY_2010-2024.epw` |
| New Jersey | Monmouth Jet Center (724084-54760) | 2007-2024 (11 years) | NSRDB | 2021 / 2015 | `Long_Branch_NJ_RMY_2007-2024.epw` |
| Pennsylvania | Allegheny County Ap (725205-14762) | 2010-2024 (15 years) | NSRDB | 2024 / 2014 | `Plum_PA_RMY_2010-2024.epw` |

## ASHRAE design-condition stations, batch 4 (50)

The next 60 stations of the same ranking, built the same way. Northeast Alabama AL and Fairhope AL had fewer than 10
complete years and were not built. 8 were left out for sensor failures in NOAA's records: New York Stewart, Newburgh NY
(40 °C on a December afternoon), Newnan Coweta County AP, Peachtree City GA (51 °C in February, -27 °C in March),
Hanford, Lemoore CA (-17 °C on a February afternoon), Dinwiddie, Petersburg VA (-36 °C in August), Olney-Noble, Richland
IL (48 °C at 4 am in May), Kirsch, LaGrange MI (-38 °C in May) and Windham, Plainfield CT (-16 °C in September), each
more than 15 °C away from ERA5 at the station, and Accomack County AP, Keller VA (34-36 °C on a January afternoon). No
station kept here has an hour more than 15 °C from ERA5.

| State | ASHRAE station (NOAA) | AMY years | Solar | Peak heat / cold year | File |
|---|---|---|---|---|---|
| North Carolina | Raleigh Executive (722201-03723) | 2007-2024 (15 years) | NSRDB | 2007 / 2010 | `Sanford_NC_RMY_2007-2024.epw` |
| Florida | Hernando County Ap (722014-12818) | 2009-2023 (15 years) | NSRDB | 2023 / 2010 | `Spring_Hill_FL_RMY_2009-2023.epw` |
| Indiana | Porter County Ap (725327-04846) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Portage_IN_RMY_2010-2024.epw` |
| Wisconsin | West Bend (726413-04875) | 2008-2023 (15 years) | NSRDB | 2012 / 2014 | `West_Bend_WI_RMY_2008-2023.epw` |
| Oklahoma | Claremore (722091-53940) | 2007-2024 (15 years) | NSRDB | 2011 / 2011 | `Claremore_OK_RMY_2007-2024.epw` |
| Illinois | Pontiac (722171-04889) | 2006-2022 (15 years) | NSRDB | 2012 / 2014 | `Pontiac_IL_RMY_2006-2022.epw` |
| Florida | Winter Haven (747931-12876) | 2009-2024 (15 years) | NSRDB | 2019 / 2010 | `Winter_Haven_FL_RMY_2009-2024.epw` |
| Kansas | Garden City (724515-23064) | 2010-2024 (15 years) | NSRDB | 2011 / 2022 | `Garden_City_KS_RMY_2010-2024.epw` |
| Texas | San Antonio Intl (722530-12921) | 2010-2024 (15 years) | NSRDB | 2023 / 2022 | `Schertz_TX_RMY_2010-2024.epw` |
| Illinois | Rock Falls (725326-04894) | 2006-2023 (13 years) | NSRDB | 2021 / 2014 | `Dixon_IL_RMY_2006-2023.epw` |
| Ohio | Akron Fulton (724303-14813) | 2010-2024 (15 years) | NSRDB | 2020 / 2014 | `Stow_OH_RMY_2010-2024.epw` |
| Georgia | Wright Aaf (722090-03875) | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Hinesville_GA_RMY_2010-2024.epw` |
| Alabama | Shelby County Ap (722300-53864) | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Alabaster_AL_RMY_2010-2024.epw` |
| Maine | Auburn-Lewiston (726184-94709) | 2006-2021 (14 years) | NSRDB | 2021 / 2009 | `Lewiston_ME_RMY_2006-2021.epw` |
| North Carolina | Charlotte-Monroe (723194-53872) | 2010-2024 (15 years) | NSRDB | 2015 / 2010 | `Indian_Trail_NC_RMY_2010-2024.epw` |
| Maine | Bangor (726070-14606) | 2011-2024 (14 years) | NSRDB | 2021 / 2015 | `Bangor_ME_RMY_2011-2024.epw` |
| Kentucky | Capital City (724233-53841) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Frankfort_KY_RMY_2010-2024.epw` |
| California | Oroville (745048-93210) | 2010-2024 (15 years) | NSRDB | 2024 / 2013 | `Oroville_CA_RMY_2010-2024.epw` |
| California | Paso Robles (723965-93209) | 2010-2024 (15 years) | NSRDB | 2017 / 2013 | `Paso_Robles_CA_RMY_2010-2024.epw` |
| Oklahoma | Watonga (720342-53947) | 2009-2024 (11 years) | NSRDB | 2022 / 2022 | `Watonga_OK_RMY_2009-2024.epw` |
| Texas | Texas Gulf Coast Regional (722527-12976) | 2009-2024 (15 years) | NSRDB | 2023 / 2014 | `Lake_Jackson_TX_RMY_2009-2024.epw` |
| Illinois | Lincoln (744672-04862) | 2009-2024 (15 years) | NSRDB | 2012 / 2014 | `Lincoln_IL_RMY_2009-2024.epw` |
| California | California Redwood Coast (725945-24283) | 2010-2024 (15 years) | NSRDB | 2019 / 2013 | `Eureka_CA_RMY_2010-2024.epw` |
| Mississippi | Moss Point Trent Lott (747688-53858) | 2010-2024 (15 years) | NSRDB | 2023 / 2010 | `Pascagoula_MS_RMY_2010-2024.epw` |
| Virginia | Winchester (724053-03717) | 2010-2024 (15 years) | NSRDB | 2010 / 2014 | `Winchester_VA_RMY_2010-2024.epw` |
| West Virginia | Wheeling Ohio County Ap (724275-14894) | 2010-2024 (15 years) | NSRDB | 2024 / 2014 | `Wheeling_WV_RMY_2010-2024.epw` |
| Texas | Bay City (720273-12981) | 2009-2024 (15 years) | NSRDB | 2023 / 2022 | `Bay_City_TX_RMY_2009-2024.epw` |
| North Carolina | Coastal Carolina (723095-93719) | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `New_Bern_NC_RMY_2010-2024.epw` |
| Ohio | Dayton Wright Brothers (724276-53859) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Miamisburg_OH_RMY_2010-2024.epw` |
| New York | Farmingdale Republic (744864-54787) | 2010-2024 (15 years) | NSRDB | 2010 / 2015 | `Northport_NY_RMY_2010-2024.epw` |
| Wyoming | Riverton (726720-24061) | 2008-2024 (15 years) | NSRDB | 2012 / 2023 | `Riverton_WY_RMY_2008-2024.epw` |
| Washington | Whidbey Island Nas (720749-24255) | 2010-2024 (15 years) | NSRDB | 2019 / 2011 | `Oak_Harbor_WA_RMY_2010-2024.epw` |
| Minnesota | Owatonna Degner (726568-04961) | 2009-2024 (15 years) | NSRDB | 2012 / 2014 | `Owatonna_MN_RMY_2009-2024.epw` |
| Pennsylvania | New Castle (720378-00122) | 2008-2024 (13 years) | NSRDB | 2011 / 2015 | `New_Castle_PA_RMY_2008-2024.epw` |
| New York | Elmira Corning (725156-14748) | 2010-2024 (15 years) | NSRDB | 2020 / 2015 | `Elmira_NY_RMY_2010-2024.epw` |
| Washington | Walla Walla (727846-24160) | 2010-2024 (15 years) | NSRDB | 2021 / 2017 | `Walla_Walla_WA_RMY_2010-2024.epw` |
| Virginia | Shannon (724033-03706) | 2006-2024 (15 years) | NSRDB | 2010 / 2015 | `Fredericksburg_VA_RMY_2006-2024.epw` |
| Oregon | Mcminnville (726881-94273) | 2010-2024 (15 years) | NSRDB | 2021 / 2013 | `McMinnville_OR_RMY_2010-2024.epw` |
| West Virginia | North Central West Virginia (724175-03802) | 2010-2024 (15 years) | NSRDB | 2024 / 2014 | `Fairmont_WV_RMY_2010-2024.epw` |
| Washington | Wenatchee Pangborn (727825-94239) | 2010-2024 (15 years) | NSRDB | 2015 / 2022 | `Wenatchee_WA_RMY_2010-2024.epw` |
| North Carolina | Davidson County Ap (722079-53888) | 2009-2024 (15 years) | NSRDB | 2015 / 2010 | `Thomasville_NC_RMY_2009-2024.epw` |
| Wisconsin | Manitowoc County Ap (726455-94897) | 2006-2023 (14 years) | NSRDB | 2006 / 2009 | `Manitowoc_WI_RMY_2006-2023.epw` |
| Florida | Destin Executive (722069-53853) | 2010-2024 (15 years) | NSRDB | 2023 / 2010 | `Fort_Walton_Beach_FL_RMY_2010-2024.epw` |
| Arkansas | Hot Springs (723415-03962) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Hot_Springs_AR_RMY_2010-2024.epw` |
| Illinois | Southern Illinois (724336-93810) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Carbondale_IL_RMY_2010-2024.epw` |
| South Carolina | Grand Strand (747915-93718) | 2010-2024 (15 years) | NSRDB | 2010 / 2010 | `Myrtle_Beach_SC_RMY_2010-2024.epw` |
| Illinois | Macomb (722157-04949) | 2006-2024 (15 years) | NSRDB | 2012 / 2014 | `Macomb_IL_RMY_2006-2024.epw` |
| New Mexico | Socorro (723620-93040) | 2010-2024 (14 years) | NSRDB | 2024 / 2011 | `Socorro_NM_RMY_2010-2024.epw` |
| Wisconsin | Stevens Point (726426-04895) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Stevens_Point_WI_RMY_2010-2024.epw` |
| Michigan | Western Michigan (725394-04839) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Holland_MI_RMY_2010-2024.epw` |

## ASHRAE design-condition stations, batch 5 (53)

The next 60 stations of the same ranking, built the same way; from this batch on, files are named after the town the
station serves. 7 were left out for sensor failures in NOAA's records, each more than 15 °C away from ERA5 at the
station: Baldwin County AP, Milledgeville GA (about 80 hours 10-15 °C too cold in summer), Bainbridge GA (-7 °C on a June
afternoon), Triangle North Executive, Wake Forest NC (59 °C on a November night), Alamogordo White Sands NM (-7 °C on a
July evening), Pullman-Moscow WA (-17 °C on a June night), Jacksonville IL (-38 °C in October) and Cairo IL (39 °C at
3 am). No station kept here has an hour more than 15 °C from ERA5.

| State | ASHRAE station (NOAA) | AMY years | Solar | Peak heat / cold year | File |
|---|---|---|---|---|---|
| Nebraska | Kearney (725526-14905) | 2009-2024 (15 years) | NSRDB | 2012 / 2014 | `Kearney_NE_RMY_2009-2024.epw` |
| Illinois | Coles County Ap (725317-53802) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Mattoon_IL_RMY_2010-2024.epw` |
| Arkansas | Russellville (723429-53920) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Russellville_AR_RMY_2010-2024.epw` |
| Louisiana | Slidell (722330-53865) | 2010-2024 (15 years) | NSRDB | 2023 / 2010 | `Slidell_LA_RMY_2010-2024.epw` |
| Wisconsin | Clintonville (726502-54832) | 2008-2024 (15 years) | NSRDB | 2012 / 2014 | `Clintonville_WI_RMY_2008-2024.epw` |
| Illinois | Albertus (722082-04876) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Freeport_IL_RMY_2010-2024.epw` |
| Georgia | Cartersville (722156-53873) | 2009-2023 (15 years) | NSRDB | 2010 / 2014 | `Cartersville_GA_RMY_2009-2023.epw` |
| Texas | Fort Worth Nas (722595-13911) | 2009-2024 (15 years) | NSRDB | 2011 / 2011 | `Weatherford_TX_RMY_2009-2024.epw` |
| Iowa | Oskaloosa (720351-54919) | 2006-2024 (14 years) | NSRDB | 2012 / 2014 | `Ottumwa_IA_RMY_2006-2024.epw` |
| Oklahoma | Bartlesville (723565-03959) | 2010-2024 (15 years) | NSRDB | 2011 / 2011 | `Bartlesville_OK_RMY_2010-2024.epw` |
| Texas | Del Rio (722610-22010) | 2010-2024 (15 years) | NSRDB | 2023 / 2011 | `Del_Rio_TX_RMY_2010-2024.epw` |
| North Carolina | Goldsboro-Wayne (746940-03708) | 2009-2024 (15 years) | NSRDB | 2010 / 2010 | `Goldsboro_NC_RMY_2009-2024.epw` |
| Wisconsin | Langlade County Ap (726626-04864) | 2009-2023 (15 years) | NSRDB | 2011 / 2014 | `Antigo_WI_RMY_2009-2023.epw` |
| Delaware | Delaware Coastal (724093-13764) | 2010-2024 (15 years) | NSRDB | 2012 / 2015 | `Georgetown_DE_RMY_2010-2024.epw` |
| California | Hollister (749179-00392) | 2010-2024 (14 years) | NSRDB | 2020 / 2013 | `Hollister_CA_RMY_2010-2024.epw` |
| Texas | Angelina County Ap (722446-93987) | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Lufkin_TX_RMY_2010-2024.epw` |
| Mississippi | Tupelo (723320-93862) | 2010-2024 (15 years) | NSRDB | 2022 / 2010 | `Tupelo_MS_RMY_2010-2024.epw` |
| Oregon | Sexton Summit (725975-24235) | 2009-2023 (15 years) | NSRDB | 2021 / 2013 | `Grants_Pass_OR_RMY_2009-2023.epw` |
| Ohio | Wayne County Ap (725216-04842) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Wooster_OH_RMY_2010-2024.epw` |
| Maine | Augusta (726185-14605) | 2010-2024 (15 years) | NSRDB | 2021 / 2015 | `Augusta_ME_RMY_2010-2024.epw` |
| Virginia | Culpeper (723098-93798) | 2009-2024 (15 years) | NSRDB | 2010 / 2015 | `Culpeper_VA_RMY_2009-2024.epw` |
| South Carolina | Pickens County Ap (720744-00271) | 2011-2024 (10 years) | NSRDB | 2011 / 2018 | `Easley_SC_RMY_2011-2024.epw` |
| New York | Glenn Falls Bennett (725220-14750) | 2010-2024 (15 years) | NSRDB | 2010 / 2015 | `Glens_Falls_NY_RMY_2010-2024.epw` |
| Arizona | Payson (723745-00374) | 2011-2024 (13 years) | NSRDB | 2020 / 2013 | `Payson_AZ_RMY_2011-2024.epw` |
| North Carolina | Lumberton (723108-13776) | 2006-2024 (15 years) | NSRDB | 2015 / 2010 | `Lumberton_NC_RMY_2006-2024.epw` |
| Arkansas | Baxter County Ap (723439-53918) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Mountain_Home_AR_RMY_2010-2024.epw` |
| Texas | Nacogdoches (722499-53948) | 2007-2023 (11 years) | NSRDB | 2023 / 2014 | `Nacogdoches_TX_RMY_2007-2023.epw` |
| Montana | Butte Mooney (727740-24135) | 2009-2024 (15 years) | NSRDB | 2024 / 2022 | `Butte_MT_RMY_2009-2024.epw` |
| Georgia | Dalton (722154-53885) | 2006-2024 (15 years) | NSRDB | 2007 / 2010 | `Dalton_GA_RMY_2006-2024.epw` |
| Wisconsin | Marshfield (726574-94985) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Marshfield_WI_RMY_2010-2024.epw` |
| Pennsylvania | Penn Valley (725105-14770) | 2010-2024 (15 years) | NSRDB | 2010 / 2015 | `Lewisburg_PA_RMY_2010-2024.epw` |
| Pennsylvania | Chester County Ap (720408-00136) | 2009-2024 (15 years) | NSRDB | 2011 / 2015 | `West_Chester_PA_RMY_2009-2024.epw` |
| Mississippi | Golden Triangle (723307-53893) | 2008-2024 (15 years) | NSRDB | 2011 / 2014 | `Starkville_MS_RMY_2008-2024.epw` |
| Ohio | Northeast Ohio (725256-04857) | 2010-2024 (15 years) | NSRDB | 2012 / 2015 | `Ashtabula_OH_RMY_2010-2024.epw` |
| Texas | Avenger Field (722192-23033) | 2008-2022 (14 years) | NSRDB | 2022 / 2022 | `Sweetwater_TX_RMY_2008-2022.epw` |
| Wyoming | Laramie (725645-24022) | 2010-2024 (15 years) | NSRDB | 2024 / 2011 | `Laramie_WY_RMY_2010-2024.epw` |
| West Virginia | Mid-Ohio Valley (724273-03804) | 2008-2024 (15 years) | NSRDB | 2024 / 2015 | `Parkersburg_WV_RMY_2008-2024.epw` |
| Indiana | Michigan City Municipal (726358-00384) | 2012-2022 (10 years) | NSRDB | 2012 / 2014 | `Michigan_City_IN_RMY_2012-2022.epw` |
| New York | Oswego County Ap (725146-54773) | 2010-2024 (15 years) | NSRDB | 2016 / 2015 | `Oswego_NY_RMY_2010-2024.epw` |
| South Dakota | Black Hills (726605-00386) | 2011-2024 (12 years) | NSRDB | 2012 / 2014 | `Sturgis_SD_RMY_2011-2024.epw` |
| New York | Hudson Valley (725036-14757) | 2010-2024 (15 years) | NSRDB | 2022 / 2015 | `Poughkeepsie_NY_RMY_2010-2024.epw` |
| Arkansas | Searcy (722188-53985) | 2008-2024 (13 years) | NSRDB | 2010 / 2014 | `Searcy_AR_RMY_2008-2024.epw` |
| Louisiana | Vicksburg Tallulah (722488-03996) | 2010-2024 (15 years) | NSRDB | 2023 / 2014 | `Vicksburg_MS_RMY_2010-2024.epw` |
| Louisiana | Acadiana (722314-53915) | 2010-2024 (15 years) | NSRDB | 2023 / 2010 | `New_Iberia_LA_RMY_2010-2024.epw` |
| Wyoming | Gillette Northeast Wyoming (726650-94023) | 2009-2024 (15 years) | NSRDB | 2012 / 2014 | `Gillette_WY_RMY_2009-2024.epw` |
| Pennsylvania | Clearfield-Lawrence Township (725119-54792) | 2009-2024 (15 years) | NSRDB | 2024 / 2015 | `Clearfield_PA_RMY_2009-2024.epw` |
| Texas | Mid-Way (720299-53966) | 2006-2022 (14 years) | NSRDB | 2022 / 2022 | `Waxahachie_TX_RMY_2006-2022.epw` |
| New York | Ithaca Tompkins (725155-94761) | 2010-2024 (15 years) | NSRDB | 2012 / 2015 | `Ithaca_NY_RMY_2010-2024.epw` |
| South Carolina | Aiken (720601-00193) | 2010-2024 (12 years) | NSRDB | 2010 / 2010 | `Aiken_SC_RMY_2010-2024.epw` |
| Illinois | Centralia (744657-53887) | 2008-2024 (15 years) | NSRDB | 2012 / 2014 | `Centralia_IL_RMY_2008-2024.epw` |
| Michigan | St Clair County Intl (725384-04888) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Port_Huron_MI_RMY_2010-2024.epw` |
| Pennsylvania | Williamsport (725140-14778) | 2010-2024 (15 years) | NSRDB | 2020 / 2014 | `Williamsport_PA_RMY_2010-2024.epw` |
| Georgia | Statesboro (747805-63818) | 2007-2024 (15 years) | NSRDB | 2008 / 2010 | `Statesboro_GA_RMY_2007-2024.epw` |

## ASHRAE design-condition stations, batch 6 (50)

The next 60 stations of the same ranking, built the same way and named after the town each station serves. 10 were left
out for sensor failures in NOAA's records, each more than 15 °C away from ERA5 at the station: Burlington WI (43 °C in
January), Big Spring TX (61 °C in April), McCampbell-Porter, Ingleside TX (about 40 summer hours more than 15 °C too
cold), Kingsville NAS TX (-17 °C on a January evening), North Bend, Coos Bay OR (0 °C on an October afternoon), Twentynine
Palms CA (43 °C on a December night), Metropolis IL (-38 °C in April), Seattle King County Intl WA (-17 °C in January),
Newton KS (-24 °C on a March morning, about 19 °C below ERA5) and Rock Springs WY (+6 to +18 °C over a December night and
day, about 17 °C above ERA5). No station kept here has an hour more than 15 °C from ERA5.

| State | ASHRAE station (NOAA) | AMY years | Solar | Peak heat / cold year | File |
|---|---|---|---|---|---|
| Tennessee | Oak Ridge (724270-53868) | 2011-2024 (14 years) | NSRDB | 2016 / 2014 | `Oak_Ridge_TN_RMY_2011-2024.epw` |
| Alabama | Folsom Field (722031-63839) | 2008-2024 (15 years) | NSRDB | 2012 / 2010 | `Cullman_AL_RMY_2008-2024.epw` |
| North Carolina | Johnston (722131-03713) | 2006-2024 (15 years) | NSRDB | 2011 / 2010 | `Smithfield_NC_RMY_2006-2024.epw` |
| Utah | Cedar City (724755-93129) | 2010-2024 (15 years) | NSRDB | 2020 / 2013 | `Cedar_City_UT_RMY_2010-2024.epw` |
| North Carolina | Harnett Regional (746936-03712) | 2006-2024 (13 years) | NSRDB | 2007 / 2014 | `Lillington_NC_RMY_2006-2024.epw` |
| Minnesota | Austin (727566-04902) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Austin_MN_RMY_2010-2024.epw` |
| Iowa | Mason City (725485-14940) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Mason_City_IA_RMY_2010-2024.epw` |
| California | China Lake (746120-93104) | 2008-2024 (14 years) | NSRDB | 2024 / 2013 | `Ridgecrest_CA_RMY_2008-2024.epw` |
| Kansas | Dodge City (724510-13985) | 2010-2024 (15 years) | NSRDB | 2011 / 2014 | `Dodge_City_KS_RMY_2010-2024.epw` |
| Minnesota | Winona (726588-04956) | 2008-2024 (15 years) | NSRDB | 2012 / 2014 | `Winona_MN_RMY_2008-2024.epw` |
| Illinois | Greater Kankakee (722127-04880) | 2010-2024 (15 years) | NSRDB | 2010 / 2014 | `Kankakee_IL_RMY_2010-2024.epw` |
| Alabama | Cairns Aaf (722269-03850) | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Enterprise_AL_RMY_2010-2024.epw` |
| Minnesota | Buffalo (722114-54901) | 2007-2024 (15 years) | NSRDB | 2007 / 2014 | `Buffalo_MN_RMY_2007-2024.epw` |
| Minnesota | Worthington (726587-94927) | 2006-2024 (15 years) | NSRDB | 2012 / 2014 | `Worthington_MN_RMY_2006-2024.epw` |
| New Hampshire | Laconia (726155-54736) | 2006-2023 (15 years) | NSRDB | 2018 / 2015 | `Laconia_NH_RMY_2006-2023.epw` |
| Idaho | Rexburg Madison County Ap (726818-94194) | 2008-2024 (15 years) | NSRDB | 2022 / 2022 | `Rexburg_ID_RMY_2008-2024.epw` |
| New Jersey | Aeroflex-Andover (724077-54779) | 2010-2024 (15 years) | NSRDB | 2022 / 2015 | `Andover_NJ_RMY_2010-2024.epw` |
| Virginia | Blue Ridge (745985-63806) | 2010-2024 (15 years) | NSRDB | 2011 / 2016 | `Martinsville_VA_RMY_2010-2024.epw` |
| Ohio | Zanesville (724286-93824) | 2010-2024 (15 years) | NSRDB | 2016 / 2014 | `Zanesville_OH_RMY_2010-2024.epw` |
| South Dakota | Aberdeen (726590-14929) | 2010-2024 (15 years) | NSRDB | 2021 / 2014 | `Aberdeen_SD_RMY_2010-2024.epw` |
| North Carolina | Asheboro (746935-03709) | 2008-2024 (15 years) | NSRDB | 2008 / 2015 | `Asheboro_NC_RMY_2008-2024.epw` |
| Iowa | Fort Dodge (725490-94933) | 2009-2023 (15 years) | NSRDB | 2012 / 2014 | `Fort_Dodge_IA_RMY_2009-2023.epw` |
| Oklahoma | Ponca City (724530-13969) | 2010-2024 (15 years) | NSRDB | 2011 / 2014 | `Ponca_City_OK_RMY_2010-2024.epw` |
| Kansas | Emporia (724556-13989) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Emporia_KS_RMY_2010-2024.epw` |
| North Carolina | Statesville (723055-63816) | 2009-2024 (15 years) | NSRDB | 2015 / 2010 | `Statesville_NC_RMY_2009-2024.epw` |
| Mississippi | Columbus Afb (723306-13825) | 2009-2024 (15 years) | NSRDB | 2010 / 2010 | `Columbus_MS_RMY_2009-2024.epw` |
| Kansas | Strother Field (724502-13932) | 2010-2024 (15 years) | NSRDB | 2011 / 2014 | `Winfield_KS_RMY_2010-2024.epw` |
| Nebraska | North Platte (725620-24023) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `North_Platte_NE_RMY_2010-2024.epw` |
| Virginia | Mountian Empire (724056-63805) | 2006-2024 (14 years) | NSRDB | 2007 / 2022 | `Marion_VA_RMY_2006-2024.epw` |
| Arkansas | Little Rock Afb (723405-03930) | 2010-2024 (15 years) | NSRDB | 2012 / 2010 | `Jacksonville_AR_RMY_2010-2024.epw` |
| West Virginia | Greenbrier Valley (724127-53801) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Lewisburg_WV_RMY_2010-2024.epw` |
| Texas | Corsicana (722469-53912) | 2009-2024 (15 years) | NSRDB | 2011 / 2011 | `Corsicana_TX_RMY_2009-2024.epw` |
| Iowa | Muscatine (725487-04950) | 2006-2024 (15 years) | NSRDB | 2012 / 2014 | `Muscatine_IA_RMY_2006-2024.epw` |
| North Carolina | Boone (722198-63819) | 2005-2022 (15 years) | NSRDB | 2006 / 2014 | `Boone_NC_RMY_2005-2022.epw` |
| Nebraska | Western Nebraska (725660-24028) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Scottsbluff_NE_RMY_2010-2024.epw` |
| New Hampshire | Keene Dillant-Hopkins (726165-94721) | 2007-2024 (12 years) | NSRDB | 2012 / 2015 | `Keene_NH_RMY_2007-2024.epw` |
| Wisconsin | Door County Cherryland Ap (726458-04824) | 2007-2024 (15 years) | NSRDB | 2022 / 2019 | `Sturgeon_Bay_WI_RMY_2007-2024.epw` |
| Kansas | Hill City (724655-93990) | 2009-2023 (15 years) | NSRDB | 2012 / 2022 | `Hill_City_KS_RMY_2009-2023.epw` |
| Kentucky | Fort Knox (724240-13807) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Fort_Knox_KY_RMY_2010-2024.epw` |
| California | Barstow-Daggett (723815-23161) | 2010-2024 (15 years) | NSRDB | 2024 / 2013 | `Barstow_CA_RMY_2010-2024.epw` |
| Alabama | Anniston (722287-13871) | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Anniston_AL_RMY_2010-2024.epw` |
| California | Tehachapi (749171-00479) | 2010-2024 (12 years) | NSRDB | 2024 / 2011 | `Tehachapi_CA_RMY_2010-2024.epw` |
| Texas | Kerrville (722537-12961) | 2010-2024 (15 years) | NSRDB | 2023 / 2022 | `Kerrville_TX_RMY_2010-2024.epw` |
| New Mexico | Gallup (723627-23081) | 2008-2024 (15 years) | NSRDB | 2020 / 2011 | `Gallup_NM_RMY_2008-2024.epw` |
| Texas | Hale County Ap (722174-23097) | 2009-2024 (15 years) | NSRDB | 2011 / 2022 | `Plainview_TX_RMY_2009-2024.epw` |
| South Dakota | Brookings (726515-94902) | 2006-2024 (15 years) | NSRDB | 2012 / 2008 | `Brookings_SD_RMY_2006-2024.epw` |
| Louisiana | Ruston (722251-53958) | 2007-2020 (11 years) | NSRDB | 2011 / 2014 | `Ruston_LA_RMY_2007-2020.epw` |
| Georgia | Winder Borrow (747809-03832) | 2006-2024 (14 years) | NSRDB | 2011 / 2010 | `Winder_GA_RMY_2006-2024.epw` |
| Louisiana | Polk Aaf (722390-03931) | 2010-2024 (15 years) | NSRDB | 2011 / 2014 | `Leesville_LA_RMY_2010-2024.epw` |
| Florida | Jacksonville Craig (747820-53860) | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Jacksonville_FL_747820_RMY_2010-2024.epw` |

## ASHRAE design-condition stations, batch 7 (51)

The next 60 stations of the same ranking, built the same way and named after the town each station serves. Akron Fulton
OH had only 9 complete years and was not built. 8 were left out for sensor failures in NOAA's records, each more than
15 °C away from ERA5 at the station: Willmar MN (47 °C in March), Bowers Field, Ellensburg WA (-18 °C on an October
afternoon), Currituck County Regional NC (-38 °C in January), Scott AFB, Belleville IL (53 °C on a July night), Defiance OH
(-17 °C in September and June), Punta Gorda FL (1 °C in October), Red Wing MN (46 °C on a June morning) and Albertville AL
(57 °C on a June night). No station kept here has an hour more than 15 °C from ERA5.

| State | ASHRAE station (NOAA) | AMY years | Solar | Peak heat / cold year | File |
|---|---|---|---|---|---|
| Florida | Crestview (722215-13884) | 2009-2024 (15 years) | NSRDB | 2011 / 2010 | `Crestview_FL_RMY_2009-2024.epw` |
| Wisconsin | Baraboo Wisconsin Dells (726503-54833) | 2009-2024 (15 years) | NSRDB | 2012 / 2014 | `Baraboo_WI_RMY_2009-2024.epw` |
| California | Lake Tahoe (725847-93230) | 2009-2024 (15 years) | NSRDB | 2024 / 2022 | `South_Lake_Tahoe_CA_RMY_2009-2024.epw` |
| Missouri | Sedalia (724453-03994) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Sedalia_MO_RMY_2010-2024.epw` |
| Kansas | Chanute (724507-13981) | 2010-2024 (15 years) | NSRDB | 2011 / 2014 | `Chanute_KS_RMY_2010-2024.epw` |
| Oregon | Klamath Falls (725895-94236) | 2010-2024 (15 years) | NSRDB | 2021 / 2013 | `Klamath_Falls_OR_RMY_2010-2024.epw` |
| Florida | St Augustine Ap (722212-92814) | 2008-2024 (15 years) | NSRDB | 2014 / 2010 | `St_Augustine_FL_RMY_2008-2024.epw` |
| Michigan | Lenawee County Ap (725404-04847) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Adrian_MI_RMY_2010-2024.epw` |
| Washington | Grant County Intl (727827-24110) | 2010-2024 (15 years) | NSRDB | 2021 / 2022 | `Moses_Lake_WA_RMY_2010-2024.epw` |
| Kansas | Hays (724518-03968) | 2009-2024 (15 years) | NSRDB | 2012 / 2022 | `Hays_KS_RMY_2009-2024.epw` |
| Kansas | Liberal (724516-23020) | 2009-2023 (15 years) | NSRDB | 2011 / 2022 | `Liberal_KS_RMY_2009-2023.epw` |
| Michigan | Charlotte (720284-04877) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Charlotte_MI_RMY_2010-2024.epw` |
| Colorado | Eagle County Regional (724675-23063) | 2008-2024 (15 years) | NSRDB | 2018 / 2013 | `Eagle_CO_RMY_2008-2024.epw` |
| Montana | Glacier Park (727790-24146) | 2010-2024 (15 years) | NSRDB | 2021 / 2017 | `Kalispell_MT_RMY_2010-2024.epw` |
| California | Blythe (747188-23158) | 2010-2024 (15 years) | NSRDB | 2024 / 2011 | `Blythe_CA_RMY_2010-2024.epw` |
| Oklahoma | Altus Afb (723520-13902) | 2009-2024 (15 years) | NSRDB | 2011 / 2022 | `Altus_OK_RMY_2009-2024.epw` |
| New York | Plattsburgh (726225-64776) | 2010-2024 (15 years) | NSRDB | 2010 / 2015 | `Plattsburgh_NY_RMY_2010-2024.epw` |
| North Carolina | Mt Airy (723177-63807) | 2008-2024 (14 years) | NSRDB | 2016 / 2022 | `Mount_Airy_NC_RMY_2008-2024.epw` |
| Missouri | Rolla (724420-13997) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Rolla_MO_RMY_2010-2024.epw` |
| Texas | Alice (722517-12932) | 2009-2024 (15 years) | NSRDB | 2009 / 2022 | `Alice_TX_RMY_2009-2024.epw` |
| Missouri | Warrensburg Skyhaven (722367-00363) | 2009-2023 (10 years) | NSRDB | 2012 / 2010 | `Warrensburg_MO_RMY_2009-2023.epw` |
| Texas | Brownwood (722666-93943) | 2006-2023 (14 years) | NSRDB | 2023 / 2011 | `Brownwood_TX_RMY_2006-2023.epw` |
| Washington | Port Angeles Fairchild (727885-94266) | 2009-2024 (15 years) | NSRDB | 2021 / 2017 | `Port_Angeles_WA_RMY_2009-2024.epw` |
| Colorado | Montrose (724765-93013) | 2010-2024 (15 years) | NSRDB | 2021 / 2013 | `Montrose_CO_RMY_2010-2024.epw` |
| Wisconsin | Sparta Fort Mccoy (726437-94940) | 2009-2024 (15 years) | NSRDB | 2012 / 2014 | `Sparta_WI_RMY_2009-2024.epw` |
| North Carolina | Western Carolina (722177-63811) | 2006-2023 (13 years) | NSRDB | 2006 / 2010 | `Andrews_NC_RMY_2006-2023.epw` |
| Minnesota | Ely (727459-94964) | 2010-2024 (15 years) | NSRDB | 2021 / 2014 | `Ely_MN_RMY_2010-2024.epw` |
| Oklahoma | Mcalester (723566-93950) | 2009-2024 (15 years) | NSRDB | 2011 / 2011 | `McAlester_OK_RMY_2009-2024.epw` |
| Louisiana | Natchitoches (722319-53943) | 2008-2024 (15 years) | NSRDB | 2023 / 2022 | `Natchitoches_LA_RMY_2008-2024.epw` |
| Nevada | Elko (725825-24121) | 2010-2024 (15 years) | NSRDB | 2021 / 2013 | `Elko_NV_RMY_2010-2024.epw` |
| Wisconsin | South Wood County Ap (726452-04826) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Wisconsin_Rapids_WI_RMY_2010-2024.epw` |
| Texas | Stephenville Clark (722600-03969) | 2010-2024 (15 years) | NSRDB | 2023 / 2022 | `Stephenville_TX_RMY_2010-2024.epw` |
| Texas | Pampa (720313-03052) | 2008-2024 (15 years) | NSRDB | 2020 / 2014 | `Pampa_TX_RMY_2008-2024.epw` |
| Minnesota | Albert Lea (726589-94968) | 2007-2024 (15 years) | NSRDB | 2012 / 2014 | `Albert_Lea_MN_RMY_2007-2024.epw` |
| Illinois | Mt Carmel (720330-63853) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Mount_Carmel_IL_RMY_2010-2024.epw` |
| Washington | Olympia (727920-24227) | 2010-2024 (15 years) | NSRDB | 2021 / 2019 | `Tumwater_WA_RMY_2010-2024.epw` |
| Arkansas | Batesville (723448-53934) | 2006-2023 (14 years) | NSRDB | 2012 / 2014 | `Batesville_AR_RMY_2006-2023.epw` |
| Maine | Caribou (727120-14607) | 2010-2024 (15 years) | NSRDB | 2010 / 2014 | `Caribou_ME_RMY_2010-2024.epw` |
| West Virginia | Raleigh County Ap (724120-03872) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Beckley_WV_RMY_2010-2024.epw` |
| Missouri | Kirksville (724455-14938) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Kirksville_MO_RMY_2010-2024.epw` |
| Illinois | Fairfield (744656-53891) | 2006-2024 (15 years) | NSRDB | 2012 / 2015 | `Fairfield_IL_RMY_2006-2024.epw` |
| West Virginia | Eastern West Virginia (724177-13734) | 2010-2024 (15 years) | NSRDB | 2010 / 2015 | `Martinsburg_WV_RMY_2010-2024.epw` |
| Ohio | Clever Field (725224-04852) | 2010-2024 (15 years) | NSRDB | 2016 / 2014 | `New_Philadelphia_OH_RMY_2010-2024.epw` |
| Missouri | Poplar Bluff (723300-03975) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Poplar_Bluff_MO_RMY_2010-2024.epw` |
| Tennessee | Dyersburg (723347-03809) | 2005-2023 (13 years) | NSRDB | 2007 / 2014 | `Dyersburg_TN_RMY_2005-2023.epw` |
| Oregon | Hermiston (726883-04113) | 2010-2024 (15 years) | NSRDB | 2021 / 2017 | `Hermiston_OR_RMY_2010-2024.epw` |
| North Carolina | Foothills (723148-63859) | 2006-2024 (11 years) | NSRDB | 2010 / 2010 | `Morganton_NC_RMY_2006-2024.epw` |
| Texas | Mineral Wells (722597-93985) | 2010-2024 (15 years) | NSRDB | 2011 / 2011 | `Mineral_Wells_TX_RMY_2010-2024.epw` |
| Oregon | Pendleton Eastern Oregon (726880-24155) | 2010-2024 (15 years) | NSRDB | 2021 / 2017 | `Pendleton_OR_RMY_2010-2024.epw` |
| Pennsylvania | Altoona-Blair County Ap (725126-14736) | 2010-2024 (15 years) | NSRDB | 2011 / 2015 | `Altoona_PA_RMY_2010-2024.epw` |
| Pennsylvania | Lafayette Hill (720304-64752) | 2007-2024 (15 years) | NSRDB | 2010 / 2015 | `Blue_Bell_PA_RMY_2007-2024.epw` |

## ASHRAE design-condition stations, batch 8 (53)

The next 60 stations of the same ranking, built the same way and named after the town each station serves. Two had fewer
than 10 complete years and were not built. 5 were left out for sensor failures in NOAA's records: Halifax Northampton,
Roanoke Rapids NC (-36 °C in August), Monterey CA (-14 °C on a November night), Columbus Rickenbacker OH (49 °C on a July
night) and Edwards AFB North, California City CA (-17 °C on a September afternoon), each more than 15 °C away from ERA5 at
the station, and Calhoun County, Port Lavaca TX, whose RMY took a January day with a -39 °C dew point. No station kept
here has an hour more than 15 °C from ERA5.

| State | ASHRAE station (NOAA) | AMY years | Solar | Peak heat / cold year | File |
|---|---|---|---|---|---|
| Minnesota | Chisholm-Hibbing (727455-94931) | 2010-2024 (15 years) | NSRDB | 2013 / 2014 | `Hibbing_MN_RMY_2010-2024.epw` |
| Wisconsin | Dodge County Ap (726509-04898) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Juneau_WI_RMY_2010-2024.epw` |
| Oklahoma | Durant (742513-53937) | 2007-2024 (15 years) | NSRDB | 2011 / 2014 | `Durant_OK_RMY_2007-2024.epw` |
| California | Truckee-Tahoe (725846-93201) | 2010-2024 (15 years) | NSRDB | 2021 / 2013 | `Truckee_CA_RMY_2010-2024.epw` |
| Wisconsin | Menomonie (720327-04995) | 2009-2024 (15 years) | NSRDB | 2012 / 2014 | `Menomonie_WI_RMY_2009-2024.epw` |
| Oklahoma | Chickasha (722071-53935) | 2008-2024 (15 years) | NSRDB | 2011 / 2022 | `Chickasha_OK_RMY_2008-2024.epw` |
| Oklahoma | Tahlequah (722199-53956) | 2010-2024 (15 years) | NSRDB | 2011 / 2011 | `Tahlequah_OK_RMY_2010-2024.epw` |
| Kansas | Great Bend (724517-13940) | 2008-2024 (15 years) | NSRDB | 2012 / 2022 | `Great_Bend_KS_RMY_2008-2024.epw` |
| Texas | Gatesville (722323-00362) | 2006-2024 (14 years) | NSRDB | 2011 / 2018 | `Gatesville_TX_RMY_2006-2024.epw` |
| California | Ukiah (725905-23275) | 2010-2024 (15 years) | NSRDB | 2024 / 2013 | `Ukiah_CA_RMY_2010-2024.epw` |
| North Carolina | Laurinburg-Maxton (723109-93782) | 2010-2024 (15 years) | NSRDB | 2022 / 2010 | `Laurinburg_NC_RMY_2010-2024.epw` |
| Texas | Garner Field (722202-12985) | 2009-2024 (15 years) | NSRDB | 2023 / 2022 | `Uvalde_TX_RMY_2009-2024.epw` |
| Maine | Waterville Lafleur (726073-14615) | 2006-2023 (13 years) | NSRDB | 2021 / 2014 | `Waterville_ME_RMY_2006-2023.epw` |
| Mississippi | Natchez-Adams County Ap (722357-03961) | 2008-2024 (15 years) | NSRDB | 2023 / 2010 | `Natchez_MS_RMY_2008-2024.epw` |
| Texas | Sulphur Springs (722362-93937) | 2009-2024 (15 years) | NSRDB | 2011 / 2014 | `Sulphur_Springs_TX_RMY_2009-2024.epw` |
| Arkansas | Blytheville (723409-53869) | 2010-2024 (15 years) | NSRDB | 2010 / 2010 | `Blytheville_AR_RMY_2010-2024.epw` |
| Michigan | Owosso (722346-54824) | 2009-2024 (15 years) | NSRDB | 2012 / 2015 | `Owosso_MI_RMY_2009-2024.epw` |
| Nevada | Boulder (720741-00269) | 2011-2024 (14 years) | NSRDB | 2024 / 2011 | `Boulder_City_NV_RMY_2011-2024.epw` |
| Washington | Columbia Gorge (726988-24219) | 2010-2024 (15 years) | NSRDB | 2021 / 2017 | `The_Dalles_OR_RMY_2010-2024.epw` |
| New Mexico | Deming (722725-23078) | 2010-2024 (15 years) | NSRDB | 2023 / 2011 | `Deming_NM_RMY_2010-2024.epw` |
| Texas | Moore County Ap (722214-03070) | 2009-2023 (15 years) | NSRDB | 2011 / 2022 | `Dumas_TX_RMY_2009-2023.epw` |
| Alabama | Alexander City (720265-63833) | 2007-2024 (15 years) | NSRDB | 2011 / 2010 | `Alexander_City_AL_RMY_2007-2024.epw` |
| Michigan | Traverse City Cherry Capital (726387-14850) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Traverse_City_MI_RMY_2010-2024.epw` |
| Georgia | Waycross-Ware County Ap (722130-13861) | 2007-2023 (15 years) | NSRDB | 2011 / 2010 | `Waycross_GA_RMY_2007-2023.epw` |
| South Dakota | Yankton Gurney (726525-94911) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Yankton_SD_RMY_2010-2024.epw` |
| North Carolina | Rockingham County Shiloh Ap (742077-03763) | 2008-2024 (15 years) | NSRDB | 2010 / 2014 | `Eden_NC_RMY_2008-2024.epw` |
| Minnesota | Bemidji (727550-14958) | 2010-2024 (15 years) | NSRDB | 2021 / 2022 | `Bemidji_MN_RMY_2010-2024.epw` |
| Michigan | Sault Sainte Marie (727340-14847) | 2010-2024 (15 years) | NSRDB | 2011 / 2014 | `Sault_Ste_Marie_MI_RMY_2010-2024.epw` |
| California | Red Bluff (725910-24216) | 2010-2024 (15 years) | NSRDB | 2024 / 2013 | `Red_Bluff_CA_RMY_2010-2024.epw` |
| Florida | Leesburg (722213-12819) | 2010-2024 (15 years) | NSRDB | 2016 / 2010 | `Leesburg_FL_RMY_2010-2024.epw` |
| Michigan | Houghton County Ap (727440-14858) | 2010-2024 (15 years) | NSRDB | 2021 / 2014 | `Houghton_MI_RMY_2010-2024.epw` |
| South Carolina | Orangeburg (723115-53854) | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Orangeburg_SC_RMY_2010-2024.epw` |
| South Dakota | Pierre (726560-24025) | 2011-2024 (14 years) | NSRDB | 2021 / 2014 | `Pierre_SD_RMY_2011-2024.epw` |
| Massachusetts | North Adams (725075-54768) | 2009-2024 (15 years) | NSRDB | 2022 / 2015 | `North_Adams_MA_RMY_2009-2024.epw` |
| Minnesota | Brainerd Lakes (726555-94938) | 2010-2024 (15 years) | NSRDB | 2021 / 2022 | `Brainerd_MN_RMY_2010-2024.epw` |
| Minnesota | New Ulm (726567-04980) | 2008-2024 (15 years) | NSRDB | 2012 / 2014 | `New_Ulm_MN_RMY_2008-2024.epw` |
| Pennsylvania | Port Meadville (725104-04843) | 2010-2024 (15 years) | NSRDB | 2010 / 2014 | `Meadville_PA_RMY_2010-2024.epw` |
| Oregon | La Grande (726884-24148) | 2007-2024 (15 years) | NSRDB | 2021 / 2019 | `La_Grande_OR_RMY_2007-2024.epw` |
| Minnesota | Fergus Falls (726572-94966) | 2010-2024 (15 years) | NSRDB | 2021 / 2014 | `Fergus_Falls_MN_RMY_2010-2024.epw` |
| Texas | Beeville Municipal (720391-00127) | 2008-2023 (14 years) | NSRDB | 2023 / 2022 | `Beeville_TX_RMY_2008-2023.epw` |
| Mississippi | Mccomb Pike County Ap (722358-93919) | 2010-2024 (15 years) | NSRDB | 2023 / 2010 | `McComb_MS_RMY_2010-2024.epw` |
| Texas | San Marcos (722539-12979) | 2007-2024 (15 years) | NSRDB | 2023 / 2022 | `San_Marcos_TX_RMY_2007-2024.epw` |
| Michigan | Delta County Ap (726480-94853) | 2010-2024 (15 years) | NSRDB | 2016 / 2014 | `Escanaba_MI_RMY_2010-2024.epw` |
| North Carolina | Shelby-Cleveland County Ap (720277-63843) | 2008-2024 (15 years) | NSRDB | 2008 / 2018 | `Shelby_NC_RMY_2008-2024.epw` |
| North Carolina | Mackall Aaf (723034-93747) | 2009-2024 (15 years) | NSRDB | 2010 / 2010 | `Pinehurst_NC_RMY_2009-2024.epw` |
| Georgia | Lee Gilmer (722185-53838) | 2009-2024 (15 years) | NSRDB | 2011 / 2010 | `Gainesville_GA_RMY_2009-2024.epw` |
| Oklahoma | Okmulgee (722164-53949) | 2008-2024 (15 years) | NSRDB | 2012 / 2014 | `Okmulgee_OK_RMY_2008-2024.epw` |
| Nebraska | Beatrice (725515-94947) | 2009-2023 (15 years) | NSRDB | 2012 / 2014 | `Beatrice_NE_RMY_2009-2023.epw` |
| Ohio | Marion (725208-04855) | 2009-2024 (15 years) | NSRDB | 2012 / 2014 | `Marion_OH_RMY_2009-2024.epw` |
| Missouri | West Plains (723484-53901) | 2009-2024 (15 years) | NSRDB | 2012 / 2014 | `West_Plains_MO_RMY_2009-2024.epw` |
| Texas | Lago Vista (720542-00166) | 2009-2023 (14 years) | NSRDB | 2022 / 2022 | `Lago_Vista_TX_RMY_2009-2023.epw` |
| Colorado | Steamboat Springs (724678-94033) | 2012-2023 (12 years) | NSRDB | 2012 / 2022 | `Steamboat_Springs_CO_RMY_2012-2023.epw` |
| Washington | Kelso-Longview (727924-24223) | 2008-2024 (15 years) | NSRDB | 2021 / 2009 | `Longview_WA_RMY_2008-2024.epw` |

## ASHRAE design-condition stations, batch 9 (46)

The next 60 stations of the same ranking, built the same way and named after the town each station serves. This batch
reaches Alaska, Hawaii and Puerto Rico. NSRDB covers southern Alaska (Kodiak, Ketchikan, Yakutat, Dutch Harbor); where it does not, the AMYs use PVGIS-ERA5, as for Anchorage and Fairbanks, so they end by 2022 or earlier.
Shemya Island, Savoonga, Kaltag and Indian Mountain AK had fewer than 10 complete years and were not built. 10 were left
out for sensor failures in NOAA's records: Windom MN (52 °C in February), Red Oak IA (51 °C in May), Dodge Center MN
(-44 °C in April), Show Low AZ (-39 °C in October), Gulf Shores AL (-19 °C in May), Cambridge MN (48 °C on a January
night) and Deadhorse AK (48 °C in February), each more than 15 °C away from ERA5 at the station, and Port Heiden AK (31 °C
in January), Cold Bay AK (stuck at -17 °C for 8 hours) and St Paul Island AK (a one-hour spike to 24 °C on 11 July 2016,
when ERA5 held at 9 °C), whose RMYs took those hours. No station kept here has an hour more than 15 °C from ERA5. At the
coolest stations (most of Alaska) heat-wave severity is measured above the station's own hot-day threshold; see Updates.

| State | ASHRAE station (NOAA) | AMY years | Solar | Peak heat / cold year | File |
|---|---|---|---|---|---|
| New York | Brookhaven Calabro (725016-54790) | 2010-2024 (15 years) | NSRDB | 2010 / 2015 | `Shirley_NY_RMY_2010-2024.epw` |
| Oklahoma | Clinton Sherman (723526-03932) | 2010-2024 (15 years) | NSRDB | 2011 / 2014 | `Burns_Flat_OK_RMY_2010-2024.epw` |
| Maine | Fryeburg Eastern Slope (726183-54772) | 2010-2024 (15 years) | NSRDB | 2021 / 2014 | `Fryeburg_ME_RMY_2010-2024.epw` |
| Maine | Sanford (726064-64709) | 2008-2024 (15 years) | NSRDB | 2024 / 2015 | `Sanford_ME_RMY_2008-2024.epw` |
| Oklahoma | Guymon (722095-03030) | 2010-2024 (15 years) | NSRDB | 2011 / 2022 | `Guymon_OK_RMY_2010-2024.epw` |
| Washington | Pierce County Ap (720388-00469) | 2008-2024 (12 years) | NSRDB | 2022 / 2013 | `Puyallup_WA_RMY_2008-2024.epw` |
| Illinois | Taylorville (744662-63817) | 2008-2023 (15 years) | NSRDB | 2012 / 2014 | `Taylorville_IL_RMY_2008-2023.epw` |
| Tennessee | Millington-Memphis (723284-93839) | 2010-2024 (15 years) | NSRDB | 2010 / 2014 | `Millington_TN_RMY_2010-2024.epw` |
| Tennessee | Crossville (723250-03847) | 2010-2024 (15 years) | NSRDB | 2012 / 2010 | `Crossville_TN_RMY_2010-2024.epw` |
| New Jersey | Mcguire Afb (724096-14706) | 2010-2024 (15 years) | NSRDB | 2010 / 2015 | `Wrightstown_NJ_RMY_2010-2024.epw` |
| Texas | Houston Hooks (722429-53910) | 2010-2024 (15 years) | NSRDB | 2023 / 2010 | `Tomball_TX_RMY_2010-2024.epw` |
| Michigan | Branch County Ap (725414-04886) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Coldwater_MI_RMY_2010-2024.epw` |
| Michigan | Menominee Regional (726487-94896) | 2005-2024 (14 years) | NSRDB | 2021 / 2019 | `Menominee_MI_RMY_2005-2024.epw` |
| Iowa | Keokuk (725456-04921) | 2007-2023 (15 years) | NSRDB | 2012 / 2014 | `Keokuk_IA_RMY_2007-2023.epw` |
| Texas | Wichita Falls Sheppard Afb (723510-13966) | 2010-2024 (15 years) | NSRDB | 2011 / 2022 | `Wichita_Falls_TX_RMY_2010-2024.epw` |
| Michigan | Big Rapids Roben-Hood (725416-14864) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Big_Rapids_MI_RMY_2010-2024.epw` |
| Washington | Skagit (720272-94282) | 2008-2024 (15 years) | NSRDB | 2021 / 2022 | `Mount_Vernon_WA_RMY_2008-2024.epw` |
| Iowa | Storm Lake (725496-04976) | 2006-2024 (13 years) | NSRDB | 2006 / 2014 | `Storm_Lake_IA_RMY_2006-2024.epw` |
| Minnesota | Fairmont (726586-94948) | 2007-2024 (12 years) | NSRDB | 2012 / 2014 | `Fairmont_MN_RMY_2007-2024.epw` |
| North Carolina | Lincoln County Ap (722128-53899) | 2006-2024 (15 years) | NSRDB | 2007 / 2018 | `Lincolnton_NC_RMY_2006-2024.epw` |
| Oklahoma | Guthrie (723537-53913) | 2009-2024 (15 years) | NSRDB | 2011 / 2022 | `Guthrie_OK_RMY_2009-2024.epw` |
| West Virginia | Mercer County Ap (724125-03859) | 2010-2024 (15 years) | NSRDB | 2012 / 2010 | `Bluefield_WV_RMY_2010-2024.epw` |
| Georgia | Vidalia (722134-63822) | 2010-2024 (15 years) | NSRDB | 2010 / 2010 | `Vidalia_GA_RMY_2010-2024.epw` |
| Idaho | Burley (725867-24133) | 2010-2024 (15 years) | NSRDB | 2021 / 2013 | `Burley_ID_RMY_2010-2024.epw` |
| Michigan | Alpena County Regional (726390-94849) | 2010-2024 (15 years) | NSRDB | 2018 / 2014 | `Alpena_MI_RMY_2010-2024.epw` |
| Michigan | Hillsdale (725409-04882) | 2009-2023 (15 years) | NSRDB | 2012 / 2014 | `Hillsdale_MI_RMY_2009-2023.epw` |
| New Mexico | Grant County Ap (722721-93063) | 2006-2024 (15 years) | NSRDB | 2023 / 2011 | `Silver_City_NM_RMY_2006-2024.epw` |
| Kentucky | Middlesboro-Bell County Ap (720353-63875) | 2008-2024 (15 years) | NSRDB | 2010 / 2014 | `Middlesboro_KY_RMY_2008-2024.epw` |
| Illinois | Thomson Tri-Township (722204-04996) | 2006-2019 (13 years) | NSRDB | 2012 / 2014 | `Savanna_IL_RMY_2006-2019.epw` |
| Kansas | Coffeyville (724519-93967) | 2010-2024 (15 years) | NSRDB | 2011 / 2014 | `Coffeyville_KS_RMY_2010-2024.epw` |
| Michigan | Southwest Michigan Regional (726355-94871) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Benton_Harbor_MI_RMY_2010-2024.epw` |
| Rhode Island | Westerly (722151-14794) | 2010-2024 (15 years) | NSRDB | 2018 / 2015 | `Westerly_RI_RMY_2010-2024.epw` |
| Arizona | Sedona (723756-00375) | 2010-2023 (12 years) | NSRDB | 2020 / 2011 | `Sedona_AZ_RMY_2010-2023.epw` |
| Puerto Rico | San Juan Marin Intl (785260-11641) | 2010-2024 (15 years) | NSRDB | 2024 / 2011 | `San_Juan_PR_RMY_2010-2024.epw` |
| Alaska | Dutch Harbor (704890-25616) | 2010-2023 (13 years) | NSRDB | 2019 / 2012 | `Dutch_Harbor_AK_RMY_2010-2023.epw` |
| Alaska | Wainwright (700300-27503) | 2006-2018 (10 years) | PVGIS-ERA5 | 2007 / 2008 | `Wainwright_AK_RMY_2006-2018.epw` |
| Alaska | Adak (704540-25704) | 2007-2022 (12 years) | PVGIS-ERA5 | 2022 / 2011 | `Adak_AK_RMY_2007-2022.epw` |
| Alaska | Bethel (702190-26615) | 2008-2022 (15 years) | PVGIS-ERA5 | 2019 / 2012 | `Bethel_AK_RMY_2008-2022.epw` |
| Alaska | Kodiak (703500-25501) | 2010-2024 (15 years) | NSRDB | 2019 / 2012 | `Kodiak_AK_RMY_2010-2024.epw` |
| Alaska | Ketchikan (703950-25325) | 2010-2024 (15 years) | NSRDB | 2018 / 2021 | `Ketchikan_AK_RMY_2010-2024.epw` |
| Alaska | Kivalina (701486-26642) | 2006-2018 (12 years) | PVGIS-ERA5 | 2014 / 2012 | `Kivalina_AK_RMY_2006-2018.epw` |
| Alaska | Northway (702910-26412) | 2006-2021 (14 years) | PVGIS-ERA5 | 2013 / 2008 | `Northway_AK_RMY_2006-2021.epw` |
| Hawaii | Hilo Intl (912850-21504) | 2010-2024 (15 years) | NSRDB | 2015 / 2017 | `Hilo_HI_RMY_2010-2024.epw` |
| Alaska | Yakutat (703610-25339) | 2010-2024 (15 years) | NSRDB | 2019 / 2012 | `Yakutat_AK_RMY_2010-2024.epw` |
| Montana | Wolf Point Clayton (727686-94017) | 2010-2024 (15 years) | NSRDB | 2021 / 2011 | `Wolf_Point_MT_RMY_2010-2024.epw` |
| Alaska | Sparrevohn (702350-26534) | 2006-2022 (13 years) | PVGIS-ERA5 | 2019 / 2009 | `Sparrevohn_AK_RMY_2006-2022.epw` |

## ASHRAE design-condition stations, batch 10 (48)

The next 60 stations of the same ranking, built the same way and named after the town each station serves, mostly in
the Mountain West and Great Plains, plus Key West FL and Kahului HI. Heat-wave severity at the coolest stations is
measured above the station's own hot-day threshold (see Updates). Anaktuvuk Pass, Selawik, Cape Romanzof and
Minchumina AK, Cando ND and Saguache CO had fewer than 10 complete years and were not built. 6 were left out for
sensor failures in NOAA's records, each with hours more than 15 °C away from ERA5 at the station: Middleton Island AK
(29 °C in December), Cape Newenham AK (38 °C in July), Kekaha HI (Barking Sands, -14 °C in April), Flag Island MN (46 °C
on a June evening), Terrell County TX (-17 °C in June) and Pagosa Springs CO (Stevens Field, -51 °C). No station kept
here has an hour more than 15 °C from ERA5.

| State | ASHRAE station (NOAA) | AMY years | Solar | Peak heat / cold year | File |
|---|---|---|---|---|---|
| Nevada | Tonopah (724855-23153) | 2008-2024 (15 years) | NSRDB | 2021 / 2013 | `Tonopah_NV_RMY_2008-2024.epw` |
| Alaska | Nome Ap (702000-26617) | 2008-2022 (15 years) | PVGIS-ERA5 | 2014 / 2012 | `Nome_AK_RMY_2008-2022.epw` |
| Texas | Alpine (720151-03049) | 2009-2023 (15 years) | NSRDB | 2023 / 2011 | `Alpine_TX_RMY_2009-2023.epw` |
| Montana | Baker (726777-94055) | 2010-2024 (15 years) | NSRDB | 2021 / 2019 | `Baker_MT_RMY_2010-2024.epw` |
| Colorado | Kit Carson County Ap (724689-03026) | 2009-2023 (15 years) | NSRDB | 2012 / 2014 | `Burlington_CO_RMY_2009-2023.epw` |
| Idaho | Challis (722142-04114) | 2009-2024 (15 years) | NSRDB | 2018 / 2017 | `Challis_ID_RMY_2009-2024.epw` |
| Nevada | Ely (724860-23154) | 2009-2024 (15 years) | NSRDB | 2020 / 2013 | `Ely_NV_RMY_2009-2024.epw` |
| Oregon | Burns (726830-94185) | 2010-2024 (15 years) | NSRDB | 2021 / 2013 | `Burns_OR_RMY_2010-2024.epw` |
| Florida | Key West Intl (722010-12836) | 2010-2024 (15 years) | NSRDB | 2023 / 2010 | `Key_West_FL_RMY_2010-2024.epw` |
| New Mexico | Raton (722678-23052) | 2009-2024 (15 years) | NSRDB | 2011 / 2022 | `Raton_NM_RMY_2009-2024.epw` |
| Nebraska | Valentine (725670-24032) | 2009-2024 (15 years) | NSRDB | 2012 / 2009 | `Valentine_NE_RMY_2009-2024.epw` |
| Nevada | Winnemucca (725830-24128) | 2010-2024 (15 years) | NSRDB | 2021 / 2013 | `Winnemucca_NV_RMY_2010-2024.epw` |
| Arizona | Page (723710-03162) | 2010-2024 (15 years) | NSRDB | 2024 / 2013 | `Page_AZ_RMY_2010-2024.epw` |
| Montana | Havre (727770-94012) | 2010-2024 (15 years) | NSRDB | 2021 / 2019 | `Havre_MT_RMY_2010-2024.epw` |
| Hawaii | Kahului Ap (911900-22516) | 2010-2024 (15 years) | NSRDB | 2019 / 2012 | `Kahului_HI_RMY_2010-2024.epw` |
| Montana | Lewistown (726776-24036) | 2010-2024 (15 years) | NSRDB | 2021 / 2019 | `Lewistown_MT_RMY_2010-2024.epw` |
| Wyoming | Yellowstone Regional (726700-24045) | 2007-2024 (15 years) | NSRDB | 2007 / 2022 | `Cody_WY_RMY_2007-2024.epw` |
| Utah | Wendover (725810-24193) | 2006-2023 (15 years) | NSRDB | 2021 / 2009 | `Wendover_UT_RMY_2006-2023.epw` |
| Idaho | Mccall (725864-94182) | 2009-2024 (15 years) | NSRDB | 2021 / 2009 | `McCall_ID_RMY_2009-2024.epw` |
| Michigan | Gogebic-Iron County Ap (727445-94926) | 2007-2024 (15 years) | NSRDB | 2021 / 2019 | `Ironwood_MI_RMY_2007-2024.epw` |
| Montana | Cut Bank (727690-24137) | 2010-2024 (15 years) | NSRDB | 2021 / 2019 | `Cut_Bank_MT_RMY_2010-2024.epw` |
| Oregon | Rome State (726875-94107) | 2010-2024 (15 years) | NSRDB | 2021 / 2013 | `Rome_OR_RMY_2010-2024.epw` |
| North Dakota | Jamestown (727535-14919) | 2010-2024 (15 years) | NSRDB | 2021 / 2022 | `Jamestown_ND_RMY_2010-2024.epw` |
| Wyoming | Big Piney-Marbleton (726710-24164) | 2009-2024 (15 years) | NSRDB | 2021 / 2019 | `Big_Piney_WY_RMY_2009-2024.epw` |
| Arizona | Safford (722747-93084) | 2010-2024 (15 years) | NSRDB | 2020 / 2011 | `Safford_AZ_RMY_2010-2024.epw` |
| Minnesota | International Falls (727470-14918) | 2009-2024 (15 years) | NSRDB | 2021 / 2014 | `International_Falls_MN_RMY_2009-2024.epw` |
| Wyoming | Rawlins (726690-24057) | 2011-2024 (13 years) | NSRDB | 2021 / 2013 | `Rawlins_WY_RMY_2011-2024.epw` |
| Colorado | Lamar (724636-03013) | 2010-2024 (15 years) | NSRDB | 2012 / 2011 | `Lamar_CO_RMY_2010-2024.epw` |
| California | Eastern Sierra (724800-23157) | 2010-2024 (15 years) | NSRDB | 2021 / 2013 | `Bishop_CA_RMY_2010-2024.epw` |
| South Dakota | Pine Ridge (726517-94039) | 2008-2024 (15 years) | NSRDB | 2012 / 2014 | `Pine_Ridge_SD_RMY_2008-2024.epw` |
| Utah | Vernal (725705-94030) | 2010-2024 (15 years) | NSRDB | 2021 / 2013 | `Vernal_UT_RMY_2010-2024.epw` |
| Idaho | Lowell (725784-04109) | 2009-2024 (15 years) | NSRDB | 2015 / 2009 | `Lowell_ID_RMY_2009-2024.epw` |
| Montana | Jordan (727684-94051) | 2010-2024 (15 years) | NSRDB | 2021 / 2010 | `Jordan_MT_RMY_2010-2024.epw` |
| Mississippi | Greenwood-Leflore (747580-13978) | 2010-2024 (15 years) | NSRDB | 2023 / 2014 | `Greenwood_MS_RMY_2010-2024.epw` |
| South Dakota | Faith (726539-94056) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Faith_SD_RMY_2010-2024.epw` |
| South Dakota | Mobridge (726685-94052) | 2010-2024 (15 years) | NSRDB | 2021 / 2011 | `Mobridge_SD_RMY_2010-2024.epw` |
| Washington | Omak (727890-94197) | 2010-2024 (15 years) | NSRDB | 2021 / 2022 | `Omak_WA_RMY_2010-2024.epw` |
| Montana | Miles City (742300-24037) | 2010-2024 (15 years) | NSRDB | 2012 / 2019 | `Miles_City_MT_RMY_2010-2024.epw` |
| Colorado | Colorado Plains (724698-24015) | 2009-2024 (15 years) | NSRDB | 2012 / 2014 | `Akron_CO_RMY_2009-2024.epw` |
| Wyoming | Sheridan (726660-24029) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Sheridan_WY_RMY_2010-2024.epw` |
| North Dakota | Dickinson Roosevelt (727630-24012) | 2009-2024 (15 years) | NSRDB | 2012 / 2009 | `Dickinson_ND_RMY_2009-2024.epw` |
| New Mexico | Clayton (723600-23051) | 2010-2024 (15 years) | NSRDB | 2012 / 2022 | `Clayton_NM_RMY_2010-2024.epw` |
| California | Alturas (725958-94299) | 2010-2024 (15 years) | NSRDB | 2021 / 2013 | `Alturas_CA_RMY_2010-2024.epw` |
| Nebraska | O’Neill (725566-04957) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `ONeill_NE_RMY_2010-2024.epw` |
| Oklahoma | West Woodward (722152-53957) | 2006-2024 (15 years) | NSRDB | 2011 / 2022 | `Woodward_OK_RMY_2006-2024.epw` |
| Michigan | Pointe Aux Barques (725386-94898) | 2008-2023 (15 years) | NSRDB | 2013 / 2015 | `Port_Austin_MI_RMY_2008-2023.epw` |
| Utah | Canyonlands Field (724776-93075) | 2009-2024 (15 years) | NSRDB | 2020 / 2009 | `Moab_UT_RMY_2009-2024.epw` |
| New York | Massena (726223-94725) | 2010-2024 (15 years) | NSRDB | 2020 / 2015 | `Massena_NY_RMY_2010-2024.epw` |

## ASHRAE design-condition stations, batch 11 (50)

The next 60 stations of the same ranking, built the same way and named after the town each station serves, mostly in
the Great Plains, the Mountain West and the upper Midwest. Harrell Field (Camden AR), Ozona TX and Edwards County
(Rocksprings TX) had fewer than 10 complete years and were not built. Wayne County KY and Mullan Pass ID lie where
NSRDB's time zone differs from the station's, so the builder does not merge their solar data and they were not built. 5
were left out for sensor failures in NOAA's records: Kailua-Kona HI (-41 °C in January), Brookings OR (-49 °C in
August), McCook NE (-17 °C in May) and Mount Shasta CA (-18 °C in July), each more than 15 °C away from ERA5 at the
station, and Apalachicola FL (a spike to 43 °C at 9 am), whose RMY took that hour. No station kept here has an hour
more than 15 °C from ERA5.

| State | ASHRAE station (NOAA) | AMY years | Solar | Peak heat / cold year | File |
|---|---|---|---|---|---|
| South Dakota | Huron (726540-14936) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Huron_SD_RMY_2010-2024.epw` |
| Nevada | Derby Field (725805-24172) | 2010-2024 (15 years) | NSRDB | 2021 / 2013 | `Fallon_NV_RMY_2010-2024.epw` |
| Texas | Pecos (722169-03058) | 2009-2023 (15 years) | NSRDB | 2011 / 2011 | `Pecos_TX_RMY_2009-2023.epw` |
| Montana | Sidney-Richland (727687-94028) | 2008-2023 (15 years) | NSRDB | 2021 / 2019 | `Sidney_MT_RMY_2008-2023.epw` |
| Wyoming | Yellowstone (726664-94173) | 2006-2024 (15 years) | NSRDB | 2007 / 2022 | `Yellowstone_Lake_WY_RMY_2006-2024.epw` |
| South Dakota | Philip (726516-24024) | 2009-2023 (15 years) | NSRDB | 2012 / 2011 | `Philip_SD_RMY_2009-2023.epw` |
| New Mexico | Carlsbad Cavern City (722687-93033) | 2010-2024 (15 years) | NSRDB | 2011 / 2011 | `Carlsbad_NM_RMY_2010-2024.epw` |
| Kentucky | Jackson Nws (724190-03889) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Jackson_KY_RMY_2010-2024.epw` |
| Minnesota | Grand Marais Ap (727454-04911) | 2010-2024 (15 years) | NSRDB | 2021 / 2014 | `Grand_Marais_MN_RMY_2010-2024.epw` |
| Kansas | Medicine Lodge (724520-03957) | 2006-2021 (15 years) | NSRDB | 2011 / 2014 | `Medicine_Lodge_KS_RMY_2006-2021.epw` |
| Wisconsin | Sawyer County Ap (726508-94973) | 2010-2024 (15 years) | NSRDB | 2021 / 2014 | `Hayward_WI_RMY_2010-2024.epw` |
| Michigan | Pellston (727347-14841) | 2010-2024 (15 years) | NSRDB | 2020 / 2014 | `Pellston_MI_RMY_2010-2024.epw` |
| Utah | Carbon County Regional (724700-93141) | 2009-2024 (15 years) | NSRDB | 2020 / 2009 | `Price_UT_RMY_2009-2024.epw` |
| Nevada | Eureka Ap (724770-03170) | 2011-2024 (14 years) | NSRDB | 2021 / 2013 | `Eureka_NV_RMY_2011-2024.epw` |
| Wyoming | Worland (726665-24062) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Worland_WY_RMY_2010-2024.epw` |
| Nebraska | Imperial (725626-24091) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Imperial_NE_RMY_2010-2024.epw` |
| Minnesota | Ortonville (727515-04982) | 2009-2024 (15 years) | NSRDB | 2021 / 2014 | `Ortonville_MN_RMY_2009-2024.epw` |
| South Dakota | Chamberlain (726530-94943) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Chamberlain_SD_RMY_2010-2024.epw` |
| Iowa | Lamoni (725499-94991) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Lamoni_IA_RMY_2010-2024.epw` |
| Colorado | Limon (724665-93010) | 2010-2024 (15 years) | NSRDB | 2012 / 2022 | `Limon_CO_RMY_2010-2024.epw` |
| New Mexico | Taos (723663-03012) | 2008-2024 (15 years) | NSRDB | 2023 / 2013 | `Taos_NM_RMY_2008-2024.epw` |
| Nebraska | Sidney (725610-24030) | 2006-2024 (15 years) | NSRDB | 2012 / 2022 | `Sidney_NE_RMY_2006-2024.epw` |
| Arizona | Grand Canyon National Park (723783-03195) | 2010-2024 (15 years) | NSRDB | 2023 / 2013 | `Grand_Canyon_AZ_RMY_2010-2024.epw` |
| South Dakota | Buffalo (726627-94037) | 2008-2023 (15 years) | NSRDB | 2021 / 2014 | `Buffalo_SD_RMY_2008-2023.epw` |
| Texas | Cotulla-La Salle County Ap (722526-12947) | 2010-2024 (15 years) | NSRDB | 2023 / 2010 | `Cotulla_TX_RMY_2010-2024.epw` |
| Nebraska | Norfolk (725560-14941) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Norfolk_NE_RMY_2010-2024.epw` |
| Texas | Childress (723660-23007) | 2010-2024 (15 years) | NSRDB | 2011 / 2022 | `Childress_TX_RMY_2010-2024.epw` |
| Maine | Greenville (726190-94626) | 2010-2024 (15 years) | NSRDB | 2024 / 2015 | `Greenville_ME_RMY_2010-2024.epw` |
| Nebraska | Broken Bow (725555-94946) | 2009-2023 (15 years) | NSRDB | 2012 / 2014 | `Broken_Bow_NE_RMY_2009-2023.epw` |
| New York | Wheeler-Sack Aaf (743700-14715) | 2010-2024 (15 years) | NSRDB | 2018 / 2015 | `Fort_Drum_NY_RMY_2010-2024.epw` |
| Colorado | Meeker (724674-94050) | 2010-2024 (15 years) | NSRDB | 2018 / 2013 | `Meeker_CO_RMY_2010-2024.epw` |
| Oklahoma | Mccurtain County Ap (723759-53990) | 2007-2024 (15 years) | NSRDB | 2012 / 2022 | `Idabel_OK_RMY_2007-2024.epw` |
| New Mexico | Truth Or Consequences (722710-93045) | 2010-2024 (15 years) | NSRDB | 2020 / 2011 | `Truth_or_Consequences_NM_RMY_2010-2024.epw` |
| Missouri | Chillicothe (724464-53916) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Chillicothe_MO_RMY_2010-2024.epw` |
| Nebraska | Thedford (722211-94087) | 2009-2024 (15 years) | NSRDB | 2012 / 2014 | `Thedford_NE_RMY_2009-2024.epw` |
| New Mexico | Tucumcari (723676-23048) | 2010-2024 (15 years) | NSRDB | 2011 / 2011 | `Tucumcari_NM_RMY_2010-2024.epw` |
| Missouri | Farmington (724454-93996) | 2006-2022 (15 years) | NSRDB | 2012 / 2014 | `Farmington_MO_RMY_2006-2022.epw` |
| Minnesota | Hallock (727478-04934) | 2009-2024 (15 years) | NSRDB | 2021 / 2014 | `Hallock_MN_RMY_2009-2024.epw` |
| New York | Wellsville (725157-54757) | 2010-2024 (15 years) | NSRDB | 2010 / 2015 | `Wellsville_NY_RMY_2010-2024.epw` |
| Vermont | Caledonia County Ap (720492-00151) | 2009-2024 (11 years) | NSRDB | 2011 / 2022 | `St_Johnsbury_VT_RMY_2009-2024.epw` |
| Wyoming | Jackson Hole (725776-24166) | 2008-2024 (15 years) | NSRDB | 2020 / 2022 | `Jackson_WY_RMY_2008-2024.epw` |
| Wyoming | Converse County Ap (725686-94057) | 2009-2024 (15 years) | NSRDB | 2012 / 2014 | `Douglas_WY_RMY_2009-2024.epw` |
| New Mexico | Grants-Milan (723625-93057) | 2008-2023 (15 years) | NSRDB | 2023 / 2011 | `Grants_NM_RMY_2008-2023.epw` |
| Oregon | Grant County Regional (726876-00387) | 2009-2024 (15 years) | NSRDB | 2021 / 2013 | `John_Day_OR_RMY_2009-2024.epw` |
| Arkansas | Mena (720172-53996) | 2006-2024 (14 years) | NSRDB | 2011 / 2024 | `Mena_AR_RMY_2006-2024.epw` |
| Wisconsin | Price County Ap (726468-54913) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Phillips_WI_RMY_2010-2024.epw` |
| Colorado | Springfield Comanche (724646-03028) | 2008-2022 (15 years) | NSRDB | 2011 / 2011 | `Springfield_CO_RMY_2008-2022.epw` |
| Nevada | Desert Rock (723870-03160) | 2010-2024 (15 years) | NSRDB | 2024 / 2011 | `Mercury_NV_RMY_2010-2024.epw` |
| Wisconsin | Eagle River (726504-54838) | 2009-2024 (15 years) | NSRDB | 2011 / 2014 | `Eagle_River_WI_RMY_2009-2024.epw` |
| Texas | Gaines County Ap (722107-03056) | 2010-2024 (15 years) | NSRDB | 2011 / 2011 | `Seminole_TX_RMY_2010-2024.epw` |

## ASHRAE design-condition stations, batch 12 (49)

The next 60 stations of the same ranking, built the same way and named after the town each station serves, mostly in
the upper Midwest, the Mountain West and Texas. Breckenridge TX had fewer than 10 complete years and was not built.
Houlton ME lies where NSRDB's time zone differs from the station's, so the builder does not merge its solar data and it
was not built. 9 were left out for sensor failures in NOAA's records: Ruidoso NM (48 °C in August), Cross City FL
(50 °C in September), Ludington MI (-39 °C in September), Lakeview OR (58 °C in March), Hoquiam WA (-17 °C in January),
Marathon FL (8 °C in March), Molokai HI (1 °C in April) and Webster NOLF MD (-46 °C in October), each more than 15 °C
away from ERA5 at the station, and St Simons Island GA (a spike to 37 °C in January), whose RMY took that hour. No
station kept here has an hour more than 15 °C from ERA5.

| State | ASHRAE station (NOAA) | AMY years | Solar | Peak heat / cold year | File |
|---|---|---|---|---|---|
| Arizona | Winslow (723740-23194) | 2010-2024 (15 years) | NSRDB | 2020 / 2013 | `Winslow_AZ_RMY_2010-2024.epw` |
| Michigan | Luce County Ap (726394-04874) | 2008-2024 (15 years) | NSRDB | 2023 / 2014 | `Newberry_MI_RMY_2008-2024.epw` |
| Alabama | Evergreen (722276-53820) | 2010-2024 (15 years) | NSRDB | 2023 / 2010 | `Evergreen_AL_RMY_2010-2024.epw` |
| New Mexico | Las Vegas (723677-23054) | 2010-2024 (15 years) | NSRDB | 2023 / 2011 | `Las_Vegas_NM_RMY_2010-2024.epw` |
| North Dakota | Garrison (727677-94041) | 2010-2024 (15 years) | NSRDB | 2021 / 2019 | `Garrison_ND_RMY_2010-2024.epw` |
| Wisconsin | Boscobel (726438-94994) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Boscobel_WI_RMY_2010-2024.epw` |
| Michigan | Roscommon County Ap (726380-94814) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Houghton_Lake_MI_RMY_2010-2024.epw` |
| Kansas | Concordia Blosser (724580-13984) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Concordia_KS_RMY_2010-2024.epw` |
| Utah | Bryce Canyon (724756-23159) | 2010-2024 (15 years) | NSRDB | 2021 / 2013 | `Bryce_Canyon_UT_RMY_2010-2024.epw` |
| Mississippi | Greenville (747680-13939) | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Greenville_MS_RMY_2010-2024.epw` |
| Michigan | Munising (720198-54813) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Munising_MI_RMY_2010-2024.epw` |
| North Dakota | Hettinger (727584-94038) | 2010-2024 (15 years) | NSRDB | 2021 / 2019 | `Hettinger_ND_RMY_2010-2024.epw` |
| Colorado | Gunnison-Crested Butte (724677-93007) | 2010-2024 (15 years) | NSRDB | 2021 / 2019 | `Gunnison_CO_RMY_2010-2024.epw` |
| Iowa | Audubon County Ap (725498-94998) | 2008-2024 (15 years) | NSRDB | 2020 / 2014 | `Audubon_IA_RMY_2008-2024.epw` |
| Oklahoma | Ada (722044-53930) | 2006-2024 (15 years) | NSRDB | 2006 / 2011 | `Ada_OK_RMY_2006-2024.epw` |
| Washington | Quillayute (727970-94240) | 2010-2024 (15 years) | NSRDB | 2016 / 2019 | `Forks_WA_RMY_2010-2024.epw` |
| Michigan | Kingsford (727437-94893) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Iron_Mountain_MI_RMY_2010-2024.epw` |
| Wyoming | Evanston (725775-04111) | 2010-2024 (15 years) | NSRDB | 2021 / 2013 | `Evanston_WY_RMY_2010-2024.epw` |
| Minnesota | Southwest Minnesota (726559-94976) | 2008-2023 (15 years) | NSRDB | 2021 / 2019 | `Marshall_MN_RMY_2008-2023.epw` |
| Montana | Dawson Community Ap (726676-24087) | 2008-2024 (15 years) | NSRDB | 2012 / 2019 | `Glendive_MT_RMY_2008-2024.epw` |
| Minnesota | Waskish (727486-04983) | 2007-2021 (15 years) | NSRDB | 2021 / 2014 | `Waskish_MN_RMY_2007-2021.epw` |
| Montana | Glasgow (727680-94008) | 2010-2024 (15 years) | NSRDB | 2021 / 2019 | `Glasgow_MT_RMY_2010-2024.epw` |
| Utah | Milford (724750-23176) | 2008-2022 (15 years) | NSRDB | 2020 / 2013 | `Milford_UT_RMY_2008-2022.epw` |
| Texas | Jasper County Ap (720296-53945) | 2009-2023 (15 years) | NSRDB | 2011 / 2022 | `Jasper_TX_RMY_2009-2023.epw` |
| Montana | Dillon (727700-24138) | 2010-2024 (15 years) | NSRDB | 2015 / 2019 | `Dillon_MT_RMY_2010-2024.epw` |
| South Carolina | Georgetown (747918-00391) | 2010-2024 (13 years) | NSRDB | 2015 / 2010 | `Georgetown_SC_RMY_2010-2024.epw` |
| New Mexico | Clines Corners (722677-03027) | 2010-2024 (15 years) | NSRDB | 2023 / 2011 | `Clines_Corners_NM_RMY_2010-2024.epw` |
| Colorado | San Luis Valley (724620-23061) | 2009-2024 (15 years) | NSRDB | 2023 / 2013 | `Alamosa_CO_RMY_2009-2024.epw` |
| Iowa | Decorah (725476-04916) | 2006-2024 (13 years) | NSRDB | 2011 / 2008 | `Decorah_IA_RMY_2006-2024.epw` |
| Texas | Curtis Field (723628-93942) | 2006-2024 (14 years) | NSRDB | 2011 / 2014 | `Brady_TX_RMY_2006-2024.epw` |
| Minnesota | Roseau (727477-04970) | 2006-2024 (15 years) | NSRDB | 2006 / 2014 | `Roseau_MN_RMY_2006-2024.epw` |
| New York | Chautauqua County Ap (725235-04720) | 2006-2023 (15 years) | NSRDB | 2012 / 2014 | `Jamestown_NY_RMY_2006-2023.epw` |
| Texas | Fort Stockton (722618-23091) | 2010-2024 (15 years) | NSRDB | 2023 / 2011 | `Fort_Stockton_TX_RMY_2010-2024.epw` |
| Colorado | Wilkerson Pass (726396-00422) | 2006-2024 (10 years) | NSRDB | 2007 / 2007 | `Wilkerson_Pass_CO_RMY_2006-2024.epw` |
| Oregon | Astoria (727910-94224) | 2009-2023 (15 years) | NSRDB | 2015 / 2013 | `Astoria_OR_RMY_2009-2023.epw` |
| Minnesota | Thief River Falls (727555-94956) | 2008-2024 (15 years) | NSRDB | 2021 / 2022 | `Thief_River_Falls_MN_RMY_2008-2024.epw` |
| Wisconsin | Burnett County Ap (722183-04972) | 2009-2024 (15 years) | NSRDB | 2021 / 2014 | `Siren_WI_RMY_2009-2024.epw` |
| Minnesota | Bigfork (727468-04928) | 2009-2024 (15 years) | NSRDB | 2021 / 2014 | `Bigfork_MN_RMY_2009-2024.epw` |
| Texas | Jim Hogg County Ap (722338-12994) | 2006-2023 (15 years) | NSRDB | 2023 / 2022 | `Hebbronville_TX_RMY_2006-2023.epw` |
| Minnesota | Alexandria (726557-14910) | 2010-2024 (15 years) | NSRDB | 2021 / 2014 | `Alexandria_MN_RMY_2010-2024.epw` |
| Pennsylvania | Indiana County Ap (725175-64706) | 2008-2023 (15 years) | NSRDB | 2020 / 2015 | `Indiana_PA_RMY_2008-2023.epw` |
| Texas | Kimble County Ap (747400-13973) | 2010-2024 (15 years) | NSRDB | 2023 / 2022 | `Junction_TX_RMY_2010-2024.epw` |
| Texas | Llano (720110-53983) | 2006-2024 (15 years) | NSRDB | 2011 / 2022 | `Llano_TX_RMY_2006-2024.epw` |
| Nevada | Fallon Nas (724885-93102) | 2010-2024 (15 years) | NSRDB | 2021 / 2013 | `Fallon_NAS_NV_RMY_2010-2024.epw` |
| Texas | Perryton Ochiltree County Ap (720315-03045) | 2009-2023 (15 years) | NSRDB | 2011 / 2022 | `Perryton_TX_RMY_2009-2023.epw` |
| South Carolina | Greenwood County Ap (723124-53874) | 2010-2024 (15 years) | NSRDB | 2016 / 2010 | `Greenwood_SC_RMY_2010-2024.epw` |
| Maine | Millinocket (726196-14610) | 2010-2024 (15 years) | NSRDB | 2020 / 2015 | `Millinocket_ME_RMY_2010-2024.epw` |
| Mississippi | University-Oxford (720541-53806) | 2009-2023 (11 years) | NSRDB | 2011 / 2014 | `Oxford_MS_RMY_2009-2023.epw` |
| South Dakota | Watertown (726546-14946) | 2010-2024 (15 years) | NSRDB | 2021 / 2014 | `Watertown_SD_RMY_2010-2024.epw` |

## ASHRAE design-condition stations, batch 13 (86)

The next 100 stations of the same ranking, built the same way and named after the town each station serves, mostly in
the Great Plains, the upper Midwest and the Mountain West. Hereford TX and North Bend WA had fewer than 10 complete
years and were not built. 12 were left out for sensor failures in NOAA's records: South Lafourche LA (-35 °C in
September), Clinton AR (42 °C on December 25), Oscoda-Wurtsmith MI (-25 °C in July), Detroit Lakes MN (38 °C at 1 am in
July), Custer SD (-46 °C on December 31), Illinois Valley IL (58 °C in January), Newport OR (-37 °C in September), Dare
County NC (-29 °C in April), Kimball NE (-13 °C in July), Allen Parish LA (56 °C in December) and Alva OK (-36 °C in
November), each more than 15 °C away from ERA5 at the station, and Stuttgart AR (a spike to 21 °C on a November
morning), whose RMY took that hour. No station kept here has an hour more than 15 °C from ERA5.

| State | ASHRAE station (NOAA) | AMY years | Solar | Peak heat / cold year | File |
|---|---|---|---|---|---|
| Colorado | La Junta (724635-23067) | 2010-2024 (15 years) | NSRDB | 2012 / 2011 | `La_Junta_CO_RMY_2010-2024.epw` |
| Colorado | Cortez (724767-93069) | 2010-2024 (15 years) | NSRDB | 2020 / 2013 | `Cortez_CO_RMY_2010-2024.epw` |
| Arizona | Bisbee Douglas (722720-93026) | 2011-2024 (11 years) | NSRDB | 2023 / 2011 | `Douglas_AZ_RMY_2011-2024.epw` |
| Maryland | Greater Cumberland (720355-03732) | 2007-2024 (14 years) | NSRDB | 2024 / 2022 | `Cumberland_MD_RMY_2007-2024.epw` |
| Georgia | Heart Of Georgia (720962-00337) | 2012-2024 (12 years) | NSRDB | 2016 / 2022 | `Eastman_GA_RMY_2012-2024.epw` |
| Oregon | Roseburg (726904-24231) | 2010-2024 (15 years) | NSRDB | 2015 / 2013 | `Roseburg_OR_RMY_2010-2024.epw` |
| Idaho | Lemhi County Ap (726865-24196) | 2007-2024 (10 years) | NSRDB | 2024 / 2022 | `Salmon_ID_RMY_2007-2024.epw` |
| Michigan | Drummond Island (720375-54844) | 2010-2024 (15 years) | NSRDB | 2024 / 2014 | `Drummond_Island_MI_RMY_2010-2024.epw` |
| New Hampshire | Lebanon (726116-94765) | 2010-2024 (15 years) | NSRDB | 2022 / 2015 | `Lebanon_NH_RMY_2010-2024.epw` |
| Minnesota | Silver Bay (727556-04905) | 2006-2020 (13 years) | NSRDB | 2006 / 2014 | `Silver_Bay_MN_RMY_2006-2020.epw` |
| Texas | Palestine (720314-93983) | 2008-2023 (15 years) | NSRDB | 2011 / 2022 | `Palestine_TX_RMY_2008-2023.epw` |
| Ohio | Albany (720397-00131) | 2009-2024 (15 years) | NSRDB | 2010 / 2014 | `Athens_OH_RMY_2009-2024.epw` |
| Minnesota | Crane Lake Scotts Spb (727473-94977) | 2007-2024 (15 years) | NSRDB | 2013 / 2014 | `Crane_Lake_MN_RMY_2007-2024.epw` |
| Colorado | Leadville Lake County Ap (724673-93009) | 2010-2024 (15 years) | NSRDB | 2023 / 2013 | `Leadville_CO_RMY_2010-2024.epw` |
| South Dakota | Mitchell (726545-94950) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Mitchell_SD_RMY_2010-2024.epw` |
| Nebraska | Searle Field (725621-94063) | 2009-2024 (15 years) | NSRDB | 2012 / 2014 | `Ogallala_NE_RMY_2009-2024.epw` |
| Idaho | Stanley Ranger Station (726824-04112) | 2010-2024 (15 years) | NSRDB | 2021 / 2013 | `Stanley_ID_RMY_2010-2024.epw` |
| Nebraska | Alliance (725635-24044) | 2008-2024 (15 years) | NSRDB | 2012 / 2022 | `Alliance_NE_RMY_2008-2024.epw` |
| Virginia | Farmville (724017-03707) | 2006-2023 (15 years) | NSRDB | 2010 / 2022 | `Farmville_VA_RMY_2006-2023.epw` |
| Nebraska | Nebraska City (725541-04993) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Nebraska_City_NE_RMY_2010-2024.epw` |
| Minnesota | Park Rapids (727453-94967) | 2010-2024 (15 years) | NSRDB | 2021 / 2014 | `Park_Rapids_MN_RMY_2010-2024.epw` |
| Minnesota | Mcgregor (720258-04997) | 2010-2024 (15 years) | NSRDB | 2021 / 2014 | `McGregor_MN_RMY_2010-2024.epw` |
| Nebraska | Hebron (722124-04998) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Hebron_NE_RMY_2010-2024.epw` |
| New Hampshire | Berlin (726160-94700) | 2010-2024 (15 years) | NSRDB | 2020 / 2015 | `Berlin_NH_RMY_2010-2024.epw` |
| Texas | Zapata County Ap (720584-00181) | 2009-2023 (12 years) | NSRDB | 2023 / 2011 | `Zapata_TX_RMY_2009-2023.epw` |
| California | Campo (747186-03164) | 2007-2019 (12 years) | NSRDB | 2016 / 2007 | `Campo_CA_RMY_2007-2019.epw` |
| New York | Adirondack (726228-94740) | 2010-2024 (15 years) | NSRDB | 2018 / 2014 | `Saranac_Lake_NY_RMY_2010-2024.epw` |
| California | Columbia (720615-00206) | 2010-2024 (12 years) | NSRDB | 2021 / 2013 | `Columbia_CA_RMY_2010-2024.epw` |
| Minnesota | Longville (727497-04984) | 2008-2023 (15 years) | NSRDB | 2021 / 2014 | `Longville_MN_RMY_2008-2023.epw` |
| Alabama | Weedon Field (720363-63872) | 2009-2024 (13 years) | NSRDB | 2011 / 2010 | `Eufaula_AL_RMY_2009-2024.epw` |
| Nebraska | Lexington (725624-14994) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Lexington_NE_RMY_2010-2024.epw` |
| Missouri | Brumley Fine (724459-53931) | 2006-2020 (10 years) | NSRDB | 2012 / 2014 | `Lake_Ozark_MO_RMY_2006-2020.epw` |
| Idaho | Mountain Home Afb (726815-24106) | 2009-2024 (15 years) | NSRDB | 2024 / 2013 | `Mountain_Home_ID_RMY_2009-2024.epw` |
| North Carolina | Northeastern (723074-03703) | 2008-2024 (15 years) | NSRDB | 2010 / 2010 | `Edenton_NC_RMY_2008-2024.epw` |
| Arizona | St Johns (723754-93027) | 2007-2021 (15 years) | NSRDB | 2020 / 2011 | `St_Johns_AZ_RMY_2007-2021.epw` |
| Pennsylvania | Bradford (725266-04751) | 2010-2024 (15 years) | NSRDB | 2024 / 2014 | `Bradford_PA_RMY_2010-2024.epw` |
| Minnesota | Baudette (727476-94961) | 2009-2024 (15 years) | NSRDB | 2022 / 2014 | `Baudette_MN_RMY_2009-2024.epw` |
| Nebraska | Brenner Field (725533-94957) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Falls_City_NE_RMY_2010-2024.epw` |
| Arkansas | Montcelo (720175-53919) | 2010-2024 (15 years) | NSRDB | 2011 / 2010 | `Monticello_AR_RMY_2010-2024.epw` |
| Arkansas | Boone County Ap (723450-13971) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Harrison_AR_RMY_2010-2024.epw` |
| Texas | Hemphill County Ap (722637-93046) | 2007-2024 (15 years) | NSRDB | 2022 / 2022 | `Canadian_TX_RMY_2007-2024.epw` |
| Iowa | Chariton (725469-04913) | 2006-2024 (12 years) | NSRDB | 2012 / 2014 | `Chariton_IA_RMY_2006-2024.epw` |
| Idaho | Sandpoint (720322-04129) | 2010-2024 (15 years) | NSRDB | 2021 / 2017 | `Sandpoint_ID_RMY_2010-2024.epw` |
| Wyoming | Greybull (726667-24048) | 2009-2024 (15 years) | NSRDB | 2021 / 2017 | `Greybull_WY_RMY_2009-2024.epw` |
| Maine | Knox County Regional (726079-94601) | 2007-2024 (15 years) | NSRDB | 2013 / 2015 | `Rockland_ME_RMY_2007-2024.epw` |
| New York | Sullivan County Ap (725145-54746) | 2007-2022 (11 years) | NSRDB | 2019 / 2015 | `Monticello_NY_RMY_2007-2022.epw` |
| Texas | Giddings Lee County Ap (722113-53979) | 2009-2023 (15 years) | NSRDB | 2023 / 2022 | `Giddings_TX_RMY_2009-2023.epw` |
| Colorado | Telluride (724627-03011) | 2008-2024 (15 years) | NSRDB | 2020 / 2013 | `Telluride_CO_RMY_2008-2024.epw` |
| Michigan | Beaver Island (722186-04892) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Beaver_Island_MI_RMY_2010-2024.epw` |
| Michigan | Gaylord (725407-04854) | 2010-2024 (15 years) | NSRDB | 2018 / 2014 | `Gaylord_MI_RMY_2010-2024.epw` |
| Georgia | Thomaston (747806-63809) | 2007-2023 (15 years) | NSRDB | 2011 / 2010 | `Thomaston_GA_RMY_2007-2023.epw` |
| Texas | Mt Pleasant (720311-53962) | 2008-2023 (15 years) | NSRDB | 2011 / 2022 | `Mount_Pleasant_TX_RMY_2008-2023.epw` |
| Iowa | Spencer (726500-14972) | 2010-2024 (15 years) | NSRDB | 2012 / 2010 | `Spencer_IA_RMY_2010-2024.epw` |
| Alabama | Troy (722267-03878) | 2010-2024 (15 years) | NSRDB | 2023 / 2010 | `Troy_AL_RMY_2010-2024.epw` |
| Illinois | Harrisburg-Raleigh (744652-53897) | 2007-2021 (15 years) | NSRDB | 2012 / 2014 | `Harrisburg_IL_RMY_2007-2021.epw` |
| Kentucky | London-Corbin (724243-03849) | 2010-2024 (15 years) | NSRDB | 2012 / 2010 | `London_KY_RMY_2010-2024.epw` |
| Colorado | Durango-La Plata County Ap (724625-93005) | 2010-2024 (15 years) | NSRDB | 2023 / 2013 | `Durango_CO_RMY_2010-2024.epw` |
| Minnesota | Fosston (727505-04929) | 2006-2020 (14 years) | NSRDB | 2006 / 2014 | `Fosston_MN_RMY_2006-2020.epw` |
| Nebraska | Ord Sharp (725524-94958) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Ord_NE_RMY_2010-2024.epw` |
| Louisiana | Hammond (722312-03908) | 2007-2024 (14 years) | NSRDB | 2011 / 2010 | `Hammond_LA_RMY_2007-2024.epw` |
| Iowa | Iowa Falls (722331-54941) | 2009-2024 (13 years) | NSRDB | 2012 / 2014 | `Iowa_Falls_IA_RMY_2009-2024.epw` |
| Wisconsin | Ashland Jfk (726419-94929) | 2010-2024 (15 years) | NSRDB | 2021 / 2014 | `Ashland_WI_RMY_2010-2024.epw` |
| Alabama | South Alabama (722275-53843) | 2010-2024 (15 years) | NSRDB | 2015 / 2010 | `Andalusia_AL_RMY_2010-2024.epw` |
| Nebraska | Columbus (725565-94951) | 2006-2024 (15 years) | NSRDB | 2012 / 2007 | `Columbus_NE_RMY_2006-2024.epw` |
| South Dakota | Sisseton (726519-94993) | 2010-2024 (15 years) | NSRDB | 2021 / 2019 | `Sisseton_SD_RMY_2010-2024.epw` |
| Colorado | Trinidad Stokes (724645-23070) | 2009-2024 (15 years) | NSRDB | 2012 / 2011 | `Trinidad_CO_RMY_2009-2024.epw` |
| South Dakota | Winner (726518-94990) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Winner_SD_RMY_2010-2024.epw` |
| Colorado | Rifle Garfield County Ap (725717-03016) | 2010-2024 (15 years) | NSRDB | 2020 / 2013 | `Rifle_CO_RMY_2010-2024.epw` |
| Iowa | Algona (725457-04904) | 2006-2024 (13 years) | NSRDB | 2012 / 2014 | `Algona_IA_RMY_2006-2024.epw` |
| Wisconsin | Rice Lake (726467-54909) | 2009-2024 (15 years) | NSRDB | 2021 / 2014 | `Rice_Lake_WI_RMY_2009-2024.epw` |
| Oregon | Tillamook (720202-00118) | 2008-2024 (12 years) | NSRDB | 2016 / 2009 | `Tillamook_OR_RMY_2008-2024.epw` |
| Iowa | Northeast Iowa (725463-14966) | 2006-2024 (15 years) | NSRDB | 2011 / 2014 | `Charles_City_IA_RMY_2006-2024.epw` |
| Nebraska | Albion (723441-54921) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Albion_NE_RMY_2010-2024.epw` |
| Georgia | Moultrie (722147-53817) | 2008-2024 (15 years) | NSRDB | 2010 / 2010 | `Moultrie_GA_RMY_2008-2024.epw` |
| Iowa | Creston (725474-04915) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Creston_IA_RMY_2010-2024.epw` |
| Nebraska | York (725512-14989) | 2006-2024 (15 years) | NSRDB | 2012 / 2009 | `York_NE_RMY_2006-2024.epw` |
| Arizona | Kingman (723700-93167) | 2010-2024 (15 years) | NSRDB | 2020 / 2013 | `Kingman_AZ_RMY_2010-2024.epw` |
| Texas | Hondo (722533-12962) | 2010-2024 (15 years) | NSRDB | 2023 / 2022 | `Hondo_TX_RMY_2010-2024.epw` |
| Virginia | Lonesome Pine (724117-63802) | 2010-2024 (15 years) | NSRDB | 2012 / 2010 | `Wise_VA_RMY_2010-2024.epw` |
| Iowa | Grinnell (725292-14976) | 2008-2024 (15 years) | NSRDB | 2012 / 2014 | `Grinnell_IA_RMY_2008-2024.epw` |
| Montana | Mission Field (726798-24150) | 2009-2024 (15 years) | NSRDB | 2012 / 2019 | `Livingston_MT_RMY_2009-2024.epw` |
| Michigan | Schoolcraft County Ap (725408-04881) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Manistique_MI_RMY_2010-2024.epw` |
| New York | Dansville (724988-94704) | 2010-2024 (15 years) | NSRDB | 2016 / 2015 | `Dansville_NY_RMY_2010-2024.epw` |
| Michigan | Copper Harbor (725387-94899) | 2008-2023 (15 years) | NSRDB | 2010 / 2015 | `Copper_Harbor_MI_RMY_2008-2023.epw` |
| Colorado | Craig-Moffat (725700-24046) | 2008-2023 (15 years) | NSRDB | 2018 / 2013 | `Craig_CO_RMY_2008-2023.epw` |
| Texas | Sonora (747335-03059) | 2007-2023 (12 years) | NSRDB | 2023 / 2011 | `Sonora_TX_RMY_2007-2023.epw` |

## ASHRAE design-condition stations, batch 14 (35)

The next 40 stations of the same ranking, built the same way and named after the town each station serves, which take
the count of US RMYs at stations with ASHRAE design conditions past 1,000. Lowcountry Regional (Walterboro SC) and
Blakely GA had fewer than 10 complete years and were not built. 3 were left out for sensor failures in NOAA's records:
Marianna FL (-34 °C in May), Chandler OK (-37 °C in August) and Graham TX (56 °C in September), each more than 15 °C
away from ERA5 at the station. No station kept here has an hour more than 15 °C from ERA5. The Mammoth Yosemite station
takes the name `Mammoth_Lakes_CA`; the RMY of Bishop Airport (Eastern Sierra, batch 10), which had that name, is now
`Bishop_CA`.

| State | ASHRAE station (NOAA) | AMY years | Solar | Peak heat / cold year | File |
|---|---|---|---|---|---|
| West Virginia | Elkins Randolph County Ap (724170-13729) | 2009-2024 (15 years) | NSRDB | 2024 / 2015 | `Elkins_WV_RMY_2009-2024.epw` |
| Nebraska | Tekamah (725527-94978) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Tekamah_NE_RMY_2010-2024.epw` |
| Vermont | Barre Knapp (726145-94705) | 2010-2024 (15 years) | NSRDB | 2010 / 2015 | `Barre_VT_RMY_2010-2024.epw` |
| Virginia | Mecklenburg-Brunswick (724118-93797) | 2008-2024 (15 years) | NSRDB | 2010 / 2015 | `South_Hill_VA_RMY_2008-2024.epw` |
| Nebraska | Ainsworth (725556-94975) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Ainsworth_NE_RMY_2010-2024.epw` |
| Georgia | Thomson (720289-63836) | 2006-2023 (15 years) | NSRDB | 2015 / 2010 | `Thomson_GA_RMY_2006-2023.epw` |
| Maryland | Cambridge Dorchester (722218-00356) | 2007-2024 (11 years) | NSRDB | 2010 / 2014 | `Cambridge_MD_RMY_2007-2024.epw` |
| Minnesota | Grand Rapids (727458-94919) | 2009-2024 (15 years) | NSRDB | 2021 / 2014 | `Grand_Rapids_MN_RMY_2009-2024.epw` |
| Michigan | Gratiot (725405-54816) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Alma_MI_RMY_2010-2024.epw` |
| Texas | Cox Field (722587-93955) | 2006-2023 (15 years) | NSRDB | 2011 / 2011 | `Paris_TX_RMY_2006-2023.epw` |
| Alabama | Greenville (720362-63874) | 2007-2024 (14 years) | NSRDB | 2019 / 2014 | `Greenville_AL_RMY_2007-2024.epw` |
| Minnesota | Hutchinson (726569-04933) | 2010-2024 (15 years) | NSRDB | 2021 / 2014 | `Hutchinson_MN_RMY_2010-2024.epw` |
| Indiana | Huntingburg (724365-53896) | 2008-2024 (15 years) | NSRDB | 2010 / 2010 | `Huntingburg_IN_RMY_2008-2024.epw` |
| South Carolina | Cheraw (720605-00197) | 2009-2024 (11 years) | NSRDB | 2024 / 2010 | `Cheraw_SC_RMY_2009-2024.epw` |
| Missouri | Ft Leonard Wood (724457-03938) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Fort_Leonard_Wood_MO_RMY_2010-2024.epw` |
| South Carolina | Williamsburg (720604-00196) | 2009-2024 (15 years) | NSRDB | 2015 / 2018 | `Kingstree_SC_RMY_2009-2024.epw` |
| Wisconsin | Tomahawk (722332-54953) | 2008-2023 (15 years) | NSRDB | 2021 / 2014 | `Tomahawk_WI_RMY_2008-2023.epw` |
| Florida | Okeechobee County Ap (722261-00360) | 2008-2023 (11 years) | NSRDB | 2008 / 2010 | `Okeechobee_FL_RMY_2008-2023.epw` |
| Minnesota | Pipestone (726566-04965) | 2006-2018 (12 years) | NSRDB | 2012 / 2014 | `Pipestone_MN_RMY_2006-2018.epw` |
| Mississippi | Tunica (722364-23903) | 2005-2024 (15 years) | NSRDB | 2010 / 2014 | `Tunica_MS_RMY_2005-2024.epw` |
| Alabama | Posey Field (720413-00138) | 2009-2024 (13 years) | NSRDB | 2010 / 2010 | `Haleyville_AL_RMY_2009-2024.epw` |
| Vermont | Rutland Southern Vermont (725165-94737) | 2007-2023 (15 years) | NSRDB | 2018 / 2014 | `Rutland_VT_RMY_2007-2023.epw` |
| Texas | Winkler County Ap (722656-23040) | 2007-2024 (15 years) | NSRDB | 2011 / 2011 | `Kermit_TX_RMY_2007-2024.epw` |
| Maine | Hancock County Bar Harbor Ap (726077-14616) | 2009-2024 (15 years) | NSRDB | 2013 / 2015 | `Bar_Harbor_ME_RMY_2009-2024.epw` |
| Kansas | Goodland (724650-23065) | 2009-2024 (15 years) | NSRDB | 2012 / 2014 | `Goodland_KS_RMY_2009-2024.epw` |
| Kentucky | Stuart Powell Field (720448-00144) | 2009-2024 (12 years) | NSRDB | 2024 / 2014 | `Danville_KY_RMY_2009-2024.epw` |
| Minnesota | Redwood Falls (726556-14992) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Redwood_Falls_MN_RMY_2010-2024.epw` |
| South Carolina | Barnwell (720602-00194) | 2010-2024 (12 years) | NSRDB | 2015 / 2010 | `Barnwell_SC_RMY_2010-2024.epw` |
| Wisconsin | Taylor County Ap (726417-54911) | 2010-2024 (15 years) | NSRDB | 2011 / 2014 | `Medford_WI_RMY_2010-2024.epw` |
| California | Mammoth Yosemite (723894-03181) | 2009-2024 (15 years) | NSRDB | 2024 / 2023 | `Mammoth_Lakes_CA_RMY_2009-2024.epw` |
| Wisconsin | Rusk County Ap (723758-54928) | 2010-2022 (12 years) | NSRDB | 2021 / 2014 | `Ladysmith_WI_RMY_2010-2022.epw` |
| Michigan | Wexford County Ap (726384-14817) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Cadillac_MI_RMY_2010-2024.epw` |
| Minnesota | Staples (727514-54910) | 2010-2024 (15 years) | NSRDB | 2021 / 2014 | `Staples_MN_RMY_2010-2024.epw` |
| Michigan | Tuscola Area Ap (722007-54828) | 2010-2024 (15 years) | NSRDB | 2012 / 2014 | `Caro_MI_RMY_2010-2024.epw` |
| Oklahoma | Grove (722092-53941) | 2006-2024 (13 years) | NSRDB | 2011 / 2011 | `Grove_OK_RMY_2006-2024.epw` |

## ASHRAE design conditions (US)

[`ashrae_design_conditions_us.csv`](ashrae_design_conditions_us.csv) gives the ASHRAE Handbook design conditions of every
US RMY's station: heating, humidification, cooling, evaporation, dehumidification and enthalpy design values and the
extreme annual dry- and wet-bulb temperatures with their 5- to 50-year return values, plus the EPW `DESIGN CONDITIONS`
line. They come from the station's TMYx file on Climate.OneBuilding.org (2025 ASHRAE Handbook, one station 2021). Where
OneBuilding lists the airport under another NOAA number, the column `same_station` is False and `ashrae_station` names
the station used, all at the same airport. The RMYs' own `DESIGN CONDITIONS` lines are left as they were: calculated from
their AMYs with the ASHRAE method.

## Quality assurance

Every city's AMYs, TMY, RMY and FRMY pass about 85 checks; see [`../QA.md`](../QA.md) for the method, the findings
(including the cold-climate RMY mean shift and station representativeness) and the per-city CSVs.

## Updates

**Ventura sensor fault removed (December 2026).** The coldest hour of the Ventura CA RMY was -17.2 °C, from a NOAA
block on the night of 3-4 September 2018 at Point Mugu in which dry bulb and dew point were both reported as -17.2 °C
for 5 hours. It sat just after a gap in the record, so the spike filter, which needs a valid hour on each side, missed
it. Those hours are now interpolated in the 2018 AMY (dew point, relative humidity and infrared recomputed), and the TMY
and RMY were rebuilt. Only September changed (149 hours). The RMY's coldest hour is now 0.6 °C.

**Heat-wave severity at cool stations (December 2026).** Severity is the cumulative excess of heat-wave Tmax above the
'temperature' threshold, 30 °C or the station's 90th-percentile daily Tmax where that is higher. At stations where no
heat wave in any AMY year averages above 30 °C, every year scored zero and the peak heat year defaulted to the first AMY
year. There, severity is now measured above the station's 90th-percentile daily Tmax, as cold spells are measured below
their percentile threshold. 13 RMYs were rebuilt from their AMYs, and only their heat waves changed:
- Washington: Mount Vernon (now 2021, the Pacific Northwest heat dome) and Oak Harbor.
- California: Eureka.
- Alaska: Adak, Bethel, Dutch Harbor, Ketchikan, Kivalina, Kodiak, Northway, Sparrevohn, Wainwright and Yakutat, most now
  2019, Alaska's record-warm summer.

St Paul Island AK was removed: its new peak heat year, 2016, rested on a one-hour sensor spike. RMYs built before batch 1
of the ASHRAE stations, such as Juneau, Anchorage, Reykjavik and Dublin, have not been rebuilt yet.

**Sky cover filled (November 2026).** In 8 cities (Bangkok, Buenos Aires, Lagos, London, Moscow, Nairobi, Riyadh,
Singapore) 13 to 153 hours had no total or opaque sky cover (EPW code 99). The AMY builder filled long cloud gaps
only from NSRDB cloud types, which PVGIS-based years do not have. These hours are now filled with the AMY
builder's own method (`amy_sourcing`):
- gaps of up to 12 hours by linear interpolation;
- longer gaps by an estimate blended to the recorded values at both ends.
  - By day, the estimate is the file's typical cover for the same clearness index.
  - By night, it is the typical cover for the same month and hour.

The EPW source flag of each filled hour is set to B, C or E. No other field changed, and each RMY and its FRMY carry
identical sky cover. New builds fill these hours when the AMYs are made.
