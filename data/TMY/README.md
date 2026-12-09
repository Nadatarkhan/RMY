# Typical Meteorological Years (TMYs): 216 cities

The ISO 15927-4 TMYs of the 216 cities with future files in [`../FRMY`](../FRMY). Each is the TMY its RMY in
[`../RMY`](../RMY) was built from: the same NOAA station, the same 15 (or fewer) recent years of AMYs and the same
solar source, rebuilt with this repository's code (`amy_sourcing/` then `tmy/`). Every file's month selection,
recorded in its `COMMENTS 1` line, was checked to match the one recorded in its RMY.

Use them to compare the RMY (and its future versions) with the usual typical year. The RMY keeps these months and
replaces some days with the peak years' heat waves and cold spells, rebalancing the monthly means, so a TMY and its
RMY share most hours: a median of 84% of hours have the same global horizontal radiation.

The station and solar records have been revised a little since the RMYs were built, so for 2 cities the ISO ranking of today's data picks a different year for one or more months. Those TMYs keep the months recorded in their RMY, and their `COMMENTS 1` line names the year ISO 15927-4 would pick now: Budapest HU (Aug=2015); Denver CO (Dec=2020).

Files are named `<City>_TMY_<first year>-<last year>.epw`.

| City | NOAA station | AMY years | Solar | File |
|---|---|---|---|---|
| Abidjan CI | 655780-99999 | 2008-2023 (15 years) | PVGIS-SARAH3 | `Abidjan_CI_TMY_2008-2023.epw` |
| Abu Dhabi AE | 412160-99999 | 2010-2023 (14 years) | PVGIS-SARAH3 | `Abu_Dhabi_AE_TMY_2010-2023.epw` |
| Accra GH | 654720-99999 | 2010-2023 (11 years) | PVGIS-SARAH3 | `Accra_GH_TMY_2010-2023.epw` |
| Adelaide AU | 946720-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Adelaide_AU_TMY_2009-2023.epw` |
| Ahmedabad IN | 426470-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Ahmedabad_IN_TMY_2009-2023.epw` |
| Albany NY | 725180-14735 | 2009-2024 (15 years) | NSRDB | `Albany_NY_TMY_2009-2024.epw` |
| Albuquerque NM | 723650-23050 | 2010-2024 (15 years) | NSRDB | `Albuquerque_NM_TMY_2010-2024.epw` |
| Alexandria EG | 623180-99999 | 2008-2022 (15 years) | PVGIS-SARAH3 | `Alexandria_EG_TMY_2008-2022.epw` |
| Algiers DZ | 603900-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Algiers_DZ_TMY_2009-2023.epw` |
| Amman JO | 402700-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Amman_JO_TMY_2009-2023.epw` |
| Amsterdam NL | 062400-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Amsterdam_NL_TMY_2009-2023.epw` |
| Anchorage AK | 702730-26451 | 2008-2022 (15 years) | PVGIS-ERA5 | `Anchorage_AK_TMY_2008-2022.epw` |
| Ankara TR | 171280-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Ankara_TR_TMY_2009-2023.epw` |
| Antananarivo MG | 670830-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Antananarivo_MG_TMY_2009-2023.epw` |
| Ashgabat TM | 388800-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Ashgabat_TM_TMY_2009-2023.epw` |
| Astana KZ | 351880-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Astana_KZ_TMY_2009-2023.epw` |
| Asuncion PY | 862180-99999 | 2008-2022 (15 years) | PVGIS-SARAH3 | `Asuncion_PY_TMY_2008-2022.epw` |
| Athens GR | 167161-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Athens_GR_TMY_2009-2023.epw` |
| Atlanta GA | 722190-13874 | 2010-2024 (15 years) | NSRDB | `Atlanta_GA_TMY_2010-2024.epw` |
| Auckland NZ | 931190-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Auckland_NZ_TMY_2009-2023.epw` |
| Austin TX | 722540-13904 | 2010-2024 (15 years) | NSRDB | `Austin_TX_TMY_2010-2024.epw` |
| Baghdad IQ | 406500-99999 | 2011-2023 (13 years) | PVGIS-SARAH3 | `Baghdad_IQ_TMY_2011-2023.epw` |
| Baku AZ | 378640-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Baku_AZ_TMY_2009-2023.epw` |
| Bamako ML | 612910-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Bamako_ML_TMY_2009-2023.epw` |
| Bandar Seri Begawan BN | 963150-99999 | 2008-2023 (15 years) | PVGIS-ERA5 | `Bandar_Seri_Begawan_BN_TMY_2008-2023.epw` |
| Bangkok TH | 484590-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Bangkok_TH_TMY_2009-2023.epw` |
| Barcelona ES | 081810-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Barcelona_ES_TMY_2009-2023.epw` |
| Baton Rouge LA | 722320-13970 | 2011-2024 (14 years) | NSRDB | `Baton_Rouge_LA_TMY_2011-2024.epw` |
| Beijing CN | 545110-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Beijing_CN_TMY_2009-2023.epw` |
| Beirut LB | 401000-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Beirut_LB_TMY_2009-2023.epw` |
| Belgrade RS | 132720-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Belgrade_RS_TMY_2009-2023.epw` |
| Bengaluru IN | 427056-99999 | 2009-2023 (12 years) | PVGIS-ERA5 | `Bengaluru_IN_TMY_2009-2023.epw` |
| Berlin DE | 103850-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Berlin_DE_TMY_2009-2023.epw` |
| Bern CH | 066310-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Bern_CH_TMY_2009-2023.epw` |
| Bishkek KG | 383531-99999 | 2008-2023 (15 years) | PVGIS-ERA5 | `Bishkek_KG_TMY_2008-2023.epw` |
| Bismarck ND | 727640-24011 | 2010-2024 (15 years) | NSRDB | `Bismarck_ND_TMY_2010-2024.epw` |
| Bogota CO | 802220-99999 | 2009-2024 (15 years) | NSRDB | `Bogota_CO_TMY_2009-2024.epw` |
| Boise ID | 726810-24131 | 2010-2024 (15 years) | NSRDB | `Boise_ID_TMY_2010-2024.epw` |
| Boston MA | 725090-14739 | 2010-2024 (15 years) | NSRDB | `Boston_MA_TMY_2010-2024.epw` |
| Brasilia BR | 833780-99999 | 2010-2024 (15 years) | NSRDB | `Brasilia_BR_TMY_2010-2024.epw` |
| Brisbane AU | 945780-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Brisbane_AU_TMY_2009-2023.epw` |
| Brussels BE | 064510-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Brussels_BE_TMY_2009-2023.epw` |
| Bucharest RO | 154200-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Bucharest_RO_TMY_2009-2023.epw` |
| Budapest HU | 128430-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Budapest_HU_TMY_2009-2023.epw` |
| Buenos Aires AR | 875760-99999 | 2008-2022 (15 years) | PVGIS-SARAH3 | `Buenos_Aires_AR_TMY_2008-2022.epw` |
| Busan KR | 471530-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Busan_KR_TMY_2009-2023.epw` |
| Cairo EG | 623660-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Cairo_EG_TMY_2009-2023.epw` |
| Calgary CA | 718770-99999 | 2009-2024 (15 years) | NSRDB | `Calgary_CA_TMY_2009-2024.epw` |
| Canberra AU | 949260-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Canberra_AU_TMY_2009-2023.epw` |
| Cape Town ZA | 688160-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Cape_Town_ZA_TMY_2009-2023.epw` |
| Cebu PH | 986460-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Cebu_PH_TMY_2009-2023.epw` |
| Chengdu CN | 562940-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Chengdu_CN_TMY_2009-2023.epw` |
| Chennai IN | 432790-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Chennai_IN_TMY_2009-2023.epw` |
| Cheyenne WY | 725640-24018 | 2010-2024 (15 years) | NSRDB | `Cheyenne_WY_TMY_2010-2024.epw` |
| Chicago IL | 725300-94846 | 2010-2024 (15 years) | NSRDB | `Chicago_IL_TMY_2010-2024.epw` |
| Chongqing CN | 575160-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Chongqing_CN_TMY_2009-2023.epw` |
| Colombo LK | 434500-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Colombo_LK_TMY_2009-2023.epw` |
| Columbus OH | 724280-14821 | 2010-2024 (15 years) | NSRDB | `Columbus_OH_TMY_2010-2024.epw` |
| Copenhagen DK | 061800-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Copenhagen_DK_TMY_2009-2023.epw` |
| Cordoba AR | 873440-99999 | 2006-2022 (15 years) | PVGIS-ERA5 | `Cordoba_AR_TMY_2006-2022.epw` |
| Dakar SN | 616410-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Dakar_SN_TMY_2009-2023.epw` |
| Dallas TX | 722580-13960 | 2011-2024 (14 years) | NSRDB | `Dallas_TX_TMY_2011-2024.epw` |
| Dar es Salaam TZ | 638940-99999 | 2007-2023 (15 years) | PVGIS-SARAH3 | `Dar_es_Salaam_TZ_TMY_2007-2023.epw` |
| Darwin AU | 941200-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Darwin_AU_TMY_2009-2023.epw` |
| Denver CO | 725650-03017 | 2009-2024 (15 years) | NSRDB | `Denver_CO_TMY_2009-2024.epw` |
| Des Moines IA | 725460-14933 | 2009-2024 (15 years) | NSRDB | `Des_Moines_IA_TMY_2009-2024.epw` |
| Detroit MI | 725375-14822 | 2008-2024 (15 years) | NSRDB | `Detroit_MI_TMY_2008-2024.epw` |
| Dhaka BD | 419220-99999 | 2008-2023 (14 years) | PVGIS-ERA5 | `Dhaka_BD_TMY_2008-2023.epw` |
| Doha QA | 411700-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Doha_QA_TMY_2009-2023.epw` |
| Dubai AE | 411940-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Dubai_AE_TMY_2009-2023.epw` |
| Dublin IE | 039690-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Dublin_IE_TMY_2009-2023.epw` |
| Duluth MN | 727450-14913 | 2010-2024 (15 years) | NSRDB | `Duluth_MN_TMY_2010-2024.epw` |
| Dushanbe TJ | 388360-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Dushanbe_TJ_TMY_2009-2023.epw` |
| Fairbanks AK | 702610-26411 | 2007-2022 (15 years) | PVGIS-ERA5 | `Fairbanks_AK_TMY_2007-2022.epw` |
| Fukuoka JP | 478080-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Fukuoka_JP_TMY_2009-2023.epw` |
| Gaborone BW | 682400-99999 | 2008-2023 (15 years) | PVGIS-SARAH3 | `Gaborone_BW_TMY_2008-2023.epw` |
| Georgetown GY | 810020-10502 | 2010-2024 (15 years) | NSRDB | `Georgetown_GY_TMY_2010-2024.epw` |
| Guadalajara MX | 766133-99999 | 2010-2024 (15 years) | NSRDB | `Guadalajara_MX_TMY_2010-2024.epw` |
| Guangzhou CN | 592870-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Guangzhou_CN_TMY_2009-2023.epw` |
| Guatemala City GT | 786410-99999 | 2010-2024 (15 years) | NSRDB | `Guatemala_City_GT_TMY_2010-2024.epw` |
| Hamburg DE | 101470-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Hamburg_DE_TMY_2009-2023.epw` |
| Hanoi VN | 488200-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Hanoi_VN_TMY_2009-2023.epw` |
| Harbin CN | 541611-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Harbin_CN_TMY_2009-2023.epw` |
| Havana CU | 782240-99999 | 2010-2024 (15 years) | NSRDB | `Havana_CU_TMY_2010-2024.epw` |
| Helena MT | 727720-24144 | 2009-2024 (15 years) | NSRDB | `Helena_MT_TMY_2009-2024.epw` |
| Helsinki FI | 029740-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Helsinki_FI_TMY_2009-2023.epw` |
| Ho Chi Minh City VN | 489000-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Ho_Chi_Minh_City_VN_TMY_2009-2023.epw` |
| Hong Kong HK | 450070-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Hong_Kong_HK_TMY_2009-2023.epw` |
| Honolulu HI | 911820-22521 | 2010-2024 (15 years) | NSRDB | `Honolulu_HI_TMY_2010-2024.epw` |
| Houston TX | 722430-12960 | 2010-2024 (15 years) | NSRDB | `Houston_TX_TMY_2010-2024.epw` |
| Hyderabad IN | 431280-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Hyderabad_IN_TMY_2009-2023.epw` |
| Indianapolis IN | 724380-93819 | 2010-2024 (15 years) | NSRDB | `Indianapolis_IN_TMY_2010-2024.epw` |
| Isfahan IR | 408000-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Isfahan_IR_TMY_2009-2023.epw` |
| Istanbul TR | 170600-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Istanbul_TR_TMY_2009-2023.epw` |
| Izmir TR | 172190-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Izmir_TR_TMY_2009-2023.epw` |
| Jakarta ID | 967490-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Jakarta_ID_TMY_2009-2023.epw` |
| Jeddah SA | 410240-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Jeddah_SA_TMY_2009-2023.epw` |
| Juneau AK | 703810-25309 | 2010-2024 (15 years) | NSRDB | `Juneau_AK_TMY_2010-2024.epw` |
| Kabul AF | 409480-99999 | 2006-2020 (15 years) | PVGIS-ERA5 | `Kabul_AF_TMY_2006-2020.epw` |
| Kampala UG | 637050-99999 | 2007-2023 (10 years) | PVGIS-SARAH3 | `Kampala_UG_TMY_2007-2023.epw` |
| Kansas City MO | 724463-13988 | 2010-2024 (15 years) | NSRDB | `Kansas_City_MO_TMY_2010-2024.epw` |
| Karachi PK | 417800-99999 | 2008-2023 (15 years) | PVGIS-ERA5 | `Karachi_PK_TMY_2008-2023.epw` |
| Kathmandu NP | 444540-99999 | 2011-2023 (10 years) | PVGIS-ERA5 | `Kathmandu_NP_TMY_2011-2023.epw` |
| Khartoum SD | 627210-99999 | 2008-2020 (13 years) | PVGIS-SARAH3 | `Khartoum_SD_TMY_2008-2020.epw` |
| Kigali RW | 643870-99999 | 2010-2023 (12 years) | PVGIS-SARAH3 | `Kigali_RW_TMY_2010-2023.epw` |
| Kingston JM | 783970-99999 | 2010-2024 (15 years) | NSRDB | `Kingston_JM_TMY_2010-2024.epw` |
| Kinshasa CD | 642100-99999 | 2011-2023 (10 years) | PVGIS-SARAH3 | `Kinshasa_CD_TMY_2011-2023.epw` |
| Kolkata IN | 428090-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Kolkata_IN_TMY_2009-2023.epw` |
| Kuala Lumpur MY | 486470-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Kuala_Lumpur_MY_TMY_2009-2023.epw` |
| Kuwait City KW | 405820-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Kuwait_City_KW_TMY_2009-2023.epw` |
| Lagos NG | 652010-99999 | 2009-2023 (11 years) | PVGIS-SARAH3 | `Lagos_NG_TMY_2009-2023.epw` |
| Lahore PK | 416410-99999 | 2006-2018 (12 years) | PVGIS-ERA5 | `Lahore_PK_TMY_2006-2018.epw` |
| Las Vegas NV | 723860-23169 | 2010-2024 (15 years) | NSRDB | `Las_Vegas_NV_TMY_2010-2024.epw` |
| Libreville GA | 645000-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Libreville_GA_TMY_2009-2023.epw` |
| Lima PE | 846280-99999 | 2007-2024 (15 years) | NSRDB | `Lima_PE_TMY_2007-2024.epw` |
| Lisbon PT | 085360-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Lisbon_PT_TMY_2009-2023.epw` |
| Lome TG | 653870-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Lome_TG_TMY_2009-2023.epw` |
| London GB | 037720-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `London_GB_TMY_2009-2023.epw` |
| Los Angeles CA | 722950-23174 | 2010-2024 (15 years) | NSRDB | `Los_Angeles_CA_TMY_2010-2024.epw` |
| Madison WI | 726410-14837 | 2010-2024 (15 years) | NSRDB | `Madison_WI_TMY_2010-2024.epw` |
| Madrid ES | 082210-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Madrid_ES_TMY_2009-2023.epw` |
| Male MV | 435550-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Male_MV_TMY_2009-2023.epw` |
| Managua NI | 787410-99999 | 2009-2024 (15 years) | NSRDB | `Managua_NI_TMY_2009-2024.epw` |
| Manama BH | 411500-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Manama_BH_TMY_2009-2023.epw` |
| Manaus BR | 823320-99999 | 2010-2024 (15 years) | NSRDB | `Manaus_BR_TMY_2010-2024.epw` |
| Manila PH | 984290-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Manila_PH_TMY_2009-2023.epw` |
| Maputo MZ | 673410-99999 | 2007-2023 (11 years) | PVGIS-SARAH3 | `Maputo_MZ_TMY_2007-2023.epw` |
| Mashhad IR | 407450-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Mashhad_IR_TMY_2009-2023.epw` |
| Melbourne AU | 948660-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Melbourne_AU_TMY_2009-2023.epw` |
| Mexico City MX | 766793-99999 | 2010-2024 (15 years) | NSRDB | `Mexico_City_MX_TMY_2010-2024.epw` |
| Miami FL | 722020-12839 | 2010-2024 (15 years) | NSRDB | `Miami_FL_TMY_2010-2024.epw` |
| Milan IT | 160800-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Milan_IT_TMY_2009-2023.epw` |
| Minneapolis MN | 726580-14922 | 2010-2024 (15 years) | NSRDB | `Minneapolis_MN_TMY_2010-2024.epw` |
| Mombasa KE | 638200-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Mombasa_KE_TMY_2009-2023.epw` |
| Monterrey MX | 763943-99999 | 2008-2024 (15 years) | NSRDB | `Monterrey_MX_TMY_2008-2024.epw` |
| Montevideo UY | 865800-99999 | 2008-2022 (15 years) | PVGIS-SARAH3 | `Montevideo_UY_TMY_2008-2022.epw` |
| Montreal CA | 713710-99999 | 2010-2024 (15 years) | NSRDB | `Montreal_CA_TMY_2010-2024.epw` |
| Moscow RU | 275155-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Moscow_RU_TMY_2009-2023.epw` |
| Mumbai IN | 430030-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Mumbai_IN_TMY_2009-2023.epw` |
| Muscat OM | 412560-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Muscat_OM_TMY_2009-2023.epw` |
| Nairobi KE | 637400-99999 | 2007-2023 (15 years) | PVGIS-SARAH3 | `Nairobi_KE_TMY_2007-2023.epw` |
| Nashville TN | 723270-13897 | 2010-2024 (15 years) | NSRDB | `Nashville_TN_TMY_2010-2024.epw` |
| New Delhi IN | 421810-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `New_Delhi_IN_TMY_2009-2023.epw` |
| New Orleans LA | 722315-53917 | 2009-2024 (15 years) | NSRDB | `New_Orleans_LA_TMY_2009-2024.epw` |
| New York NY | 744860-94789 | 2010-2024 (15 years) | NSRDB | `New_York_NY_TMY_2010-2024.epw` |
| Niamey NE | 610520-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Niamey_NE_TMY_2009-2023.epw` |
| Oklahoma City OK | 723530-13967 | 2010-2024 (15 years) | NSRDB | `Oklahoma_City_OK_TMY_2010-2024.epw` |
| Osaka JP | 477720-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Osaka_JP_TMY_2009-2023.epw` |
| Oslo NO | 014920-99999 | 2007-2023 (15 years) | PVGIS-SARAH3 | `Oslo_NO_TMY_2007-2023.epw` |
| Ottawa CA | 716280-99999 | 2010-2024 (15 years) | NSRDB | `Ottawa_CA_TMY_2010-2024.epw` |
| Ouagadougou BF | 655030-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Ouagadougou_BF_TMY_2009-2023.epw` |
| Panama City PA | 787920-99999 | 2009-2024 (15 years) | NSRDB | `Panama_City_PA_TMY_2009-2024.epw` |
| Paris FR | 071490-99999 | 2008-2023 (15 years) | PVGIS-SARAH3 | `Paris_FR_TMY_2008-2023.epw` |
| Perth AU | 946100-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Perth_AU_TMY_2009-2023.epw` |
| Philadelphia PA | 724080-13739 | 2010-2024 (15 years) | NSRDB | `Philadelphia_PA_TMY_2010-2024.epw` |
| Phnom Penh KH | 489910-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Phnom_Penh_KH_TMY_2009-2023.epw` |
| Phoenix AZ | 722780-23183 | 2010-2024 (15 years) | NSRDB | `Phoenix_AZ_TMY_2010-2024.epw` |
| Port Louis MU | 619900-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Port_Louis_MU_TMY_2009-2023.epw` |
| Port of Spain TT | 789700-11634 | 2008-2024 (15 years) | NSRDB | `Port_of_Spain_TT_TMY_2008-2024.epw` |
| Portland OR | 726980-24229 | 2010-2024 (15 years) | NSRDB | `Portland_OR_TMY_2010-2024.epw` |
| Porto Alegre BR | 839710-99999 | 2008-2022 (15 years) | PVGIS-SARAH3 | `Porto_Alegre_BR_TMY_2008-2022.epw` |
| Prague CZ | 115180-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Prague_CZ_TMY_2009-2023.epw` |
| Rabat MA | 601350-99999 | 2007-2023 (15 years) | PVGIS-SARAH3 | `Rabat_MA_TMY_2007-2023.epw` |
| Recife BR | 828990-99999 | 2010-2024 (15 years) | NSRDB | `Recife_BR_TMY_2010-2024.epw` |
| Reykjavik IS | 040300-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Reykjavik_IS_TMY_2009-2023.epw` |
| Richmond VA | 724010-13740 | 2010-2024 (15 years) | NSRDB | `Richmond_VA_TMY_2010-2024.epw` |
| Riga LV | 264225-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Riga_LV_TMY_2009-2023.epw` |
| Rio de Janeiro BR | 837460-99999 | 2008-2022 (15 years) | PVGIS-SARAH3 | `Rio_de_Janeiro_BR_TMY_2008-2022.epw` |
| Riyadh SA | 404370-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Riyadh_SA_TMY_2009-2023.epw` |
| Rome IT | 162390-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Rome_IT_TMY_2009-2023.epw` |
| Sacramento CA | 724830-23232 | 2010-2024 (15 years) | NSRDB | `Sacramento_CA_TMY_2010-2024.epw` |
| Saint Petersburg RU | 260630-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Saint_Petersburg_RU_TMY_2009-2023.epw` |
| Salem OR | 726940-24232 | 2010-2024 (15 years) | NSRDB | `Salem_OR_TMY_2010-2024.epw` |
| Salt Lake City UT | 725720-24127 | 2010-2024 (15 years) | NSRDB | `Salt_Lake_City_UT_TMY_2010-2024.epw` |
| Salvador BR | 832480-99999 | 2010-2024 (15 years) | NSRDB | `Salvador_BR_TMY_2010-2024.epw` |
| San Antonio TX | 722523-12970 | 2010-2024 (15 years) | NSRDB | `San_Antonio_TX_TMY_2010-2024.epw` |
| San Diego CA | 722900-23188 | 2010-2024 (15 years) | NSRDB | `San_Diego_CA_TMY_2010-2024.epw` |
| San Francisco CA | 724940-23234 | 2010-2024 (15 years) | NSRDB | `San_Francisco_CA_TMY_2010-2024.epw` |
| Santa Fe NM | 723656-23049 | 2010-2024 (15 years) | NSRDB | `Santa_Fe_NM_TMY_2010-2024.epw` |
| Santiago CL | 855740-99999 | 2007-2022 (15 years) | PVGIS-ERA5 | `Santiago_CL_TMY_2007-2022.epw` |
| Santo Domingo DO | 784850-99999 | 2009-2024 (15 years) | NSRDB | `Santo_Domingo_DO_TMY_2009-2024.epw` |
| Sao Paulo BR | 830750-99999 | 2008-2022 (15 years) | PVGIS-SARAH3 | `Sao_Paulo_BR_TMY_2008-2022.epw` |
| Sapporo JP | 474120-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Sapporo_JP_TMY_2009-2023.epw` |
| Seattle WA | 727930-24233 | 2010-2024 (15 years) | NSRDB | `Seattle_WA_TMY_2010-2024.epw` |
| Seoul KR | 471100-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Seoul_KR_TMY_2009-2023.epw` |
| Shanghai CN | 583670-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Shanghai_CN_TMY_2009-2023.epw` |
| Shenzhen CN | 594930-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Shenzhen_CN_TMY_2009-2023.epw` |
| Singapore SG | 486980-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Singapore_SG_TMY_2009-2023.epw` |
| Sofia BG | 156140-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Sofia_BG_TMY_2009-2023.epw` |
| St Louis MO | 725314-03960 | 2010-2024 (15 years) | NSRDB | `St_Louis_MO_TMY_2010-2024.epw` |
| Stockholm SE | 024640-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Stockholm_SE_TMY_2009-2023.epw` |
| Suva FJ | 916830-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Suva_FJ_TMY_2009-2023.epw` |
| Sydney AU | 947670-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Sydney_AU_TMY_2009-2023.epw` |
| Taipei TW | 466960-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Taipei_TW_TMY_2009-2023.epw` |
| Tallahassee FL | 722140-93805 | 2010-2024 (15 years) | NSRDB | `Tallahassee_FL_TMY_2010-2024.epw` |
| Tashkent UZ | 384570-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Tashkent_UZ_TMY_2009-2023.epw` |
| Tegucigalpa HN | 787200-99999 | 2007-2024 (14 years) | NSRDB | `Tegucigalpa_HN_TMY_2007-2024.epw` |
| Tehran IR | 407540-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Tehran_IR_TMY_2009-2023.epw` |
| Tel Aviv IL | 401800-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Tel_Aviv_IL_TMY_2009-2023.epw` |
| Tirana AL | 136150-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Tirana_AL_TMY_2009-2023.epw` |
| Tokyo JP | 476710-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Tokyo_JP_TMY_2009-2023.epw` |
| Toronto CA | 712650-99999 | 2010-2024 (15 years) | NSRDB | `Toronto_CA_TMY_2010-2024.epw` |
| Tunis TN | 607150-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Tunis_TN_TMY_2009-2023.epw` |
| Ulaanbaatar MN | 442920-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Ulaanbaatar_MN_TMY_2009-2023.epw` |
| Urumqi CN | 514635-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Urumqi_CN_TMY_2009-2023.epw` |
| Vancouver CA | 718920-99999 | 2010-2024 (15 years) | NSRDB | `Vancouver_CA_TMY_2010-2024.epw` |
| Vienna AT | 110360-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Vienna_AT_TMY_2009-2023.epw` |
| Vilnius LT | 267300-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Vilnius_LT_TMY_2009-2023.epw` |
| Warsaw PL | 123750-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Warsaw_PL_TMY_2009-2023.epw` |
| Washington Dulles VA | 724030-93738 | 2010-2024 (15 years) | NSRDB | `Washington_Dulles_VA_TMY_2010-2024.epw` |
| Wellington NZ | 934360-00488 | 2009-2023 (15 years) | PVGIS-ERA5 | `Wellington_NZ_TMY_2009-2023.epw` |
| Wuhan CN | 574940-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Wuhan_CN_TMY_2009-2023.epw` |
| Xian CN | 570360-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Xian_CN_TMY_2009-2023.epw` |
| Yangon MM | 480970-99999 | 2009-2023 (15 years) | PVGIS-ERA5 | `Yangon_MM_TMY_2009-2023.epw` |
| Yerevan AM | 353946-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Yerevan_AM_TMY_2009-2023.epw` |
| Zagreb HR | 142400-99999 | 2009-2023 (15 years) | PVGIS-SARAH3 | `Zagreb_HR_TMY_2009-2023.epw` |
