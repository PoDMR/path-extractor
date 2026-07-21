// Silence compiler warnings. The datatypes are modelled according
// to the wikidata json data model and contain all fields from the model, even
// if we do not use all information.
#![allow(missing_docs)]
#![allow(clippy::missing_docs_in_private_items)]
#![allow(dead_code)]

use crate::storage::data_types::{CalendarModel, Coord, DataValue, MonolinText, Quantity, Time};
use lazy_static::lazy_static;
use ordered_float::NotNan;
use regex::Regex;
use serde::de::Error;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub fn match_date<E: Error>(date_str: &str) -> Result<(i64, u8, u8, u8, u8, u8), E> {
    lazy_static! {
        static ref RE: Regex =
            Regex::new(r"^([+-]\d+)-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})Z$").unwrap();
    }
    let cap = RE
        .captures_iter(date_str)
        .next()
        .ok_or_else(|| E::custom(format!("Could not parse date: {date_str}")))?;

    Ok((
        cap[1].parse().unwrap(),
        cap[2].parse().unwrap(),
        cap[3].parse().unwrap(),
        cap[4].parse().unwrap(),
        cap[5].parse().unwrap(),
        cap[6].parse().unwrap(),
    )) //cannot fail due to regex structure
}

/// Top level structure of a wikidata item
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WikidataItem {
    pub id: String,
    #[serde(rename = "type")]
    pub type_field: String,
    pub datatype: Option<String>, // not to be confused with a datatype of a snak; usually this is just "wikibase-item"

    #[serde(with = "tuple_vec_map")]
    pub labels: Vec<(String, LabDescEntry)>,

    #[serde(with = "tuple_vec_map")]
    pub descriptions: Vec<(String, LabDescEntry)>,

    #[serde(with = "tuple_vec_map")]
    pub aliases: Vec<(String, Vec<LabDescEntry>)>,

    #[serde(with = "tuple_vec_map")]
    pub claims: Vec<(String, Vec<Claim>)>,

    #[serde(default)]
    #[serde(with = "tuple_vec_map")]
    pub sitelinks: Vec<(String, Sitelink)>,

    #[serde(default)]
    #[serde(with = "tuple_vec_map")]
    pub lemmas: Vec<(String, Vec<LabDescEntry>)>,

    pub forms: Option<Vec<Form>>,

    pub senses: Option<Vec<Sense>>,
}

/// labels and descriptions have the same structure
#[derive(Debug, Deserialize)]
pub struct LabDescEntry {
    pub value: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Form {
    pub id: String,

    pub representations: Vec<LabDescEntry>,
    pub grammatical_features: Vec<String>,

    pub claims: HashMap<String, Vec<Claim>>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Sense {
    pub id: String,
    pub glosses: Vec<LabDescEntry>,
    pub claims: HashMap<String, Vec<Claim>>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Claim {
    pub mainsnak: Snak,
    #[serde(rename = "type")]
    pub type_field: String, //according to wikidata, this is always "statement"
    pub id: String,
    pub rank: String,
    #[serde(default)]
    #[serde(with = "tuple_vec_map")]
    pub qualifiers: Vec<(String, Vec<Snak>)>,
    pub references: Option<Vec<Reference>>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Sitelink {
    pub site: String,

    pub title: String,

    pub badges: Vec<String>,

    pub url: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Reference {
    pub hash: String,

    pub snaks: HashMap<String, Vec<Snak>>,

    #[serde(rename = "snaks-order")]
    pub order: Vec<String>,
}

#[derive(Deserialize, Debug)]
#[serde(rename_all = "camelCase")]
pub enum SnakType {
    Value,
    Somevalue,
    Novalue,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Snak {
    pub snaktype: SnakType,

    pub property: String,
    #[serde(default)]
    pub datatype: SnakDatatype,

    pub datavalue: Option<Data>, // what happens to somevalue and novalue nodes (currently data = NULL node)
}

#[derive(Deserialize, Debug)]
#[serde(rename_all = "kebab-case")]
#[derive(Default)]
pub enum SnakDatatype {
    ExternalId,
    String,
    GeoShape,
    #[serde(rename = "commonsMedia")]
    CommonsMedia,
    Url,
    Math,
    MusicalNotation,
    TabularData,
    GlobeCoordinate,
    WikibaseItem,
    WikibaseProperty,
    WikibaseLexeme,
    WikibaseSense,
    WikibaseForm,
    Quantity,
    Time,
    Monolingualtext,
    EntitySchema,
    #[default]
    Missing,
}


#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Data {
    pub value: SuperDatatype,

    #[serde(rename = "type")]
    pub field_type: String,
}

// SuperDatatype consists of the superclasses of datatypes that have to be treated differently when they are converted into DataValues
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum SuperDatatype {
    String(String),

    Entityid(EntityType),

    Globecoordinate(WikiCoord),

    Quantity(Quantity),
    Time(WikiTime),

    MonolinText(MonolinText),
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EntityType {
    // The following fields are defined in json but unused because the content is redundant.
    // Therefore, this is in a comment.
    //
    //    #[serde(rename = "entity-type")]
    //    entity_type: String,
    //    #[serde(rename = "numeric-id")]
    //    numeric_id: Option<i64>,
    id: String,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct WikiCoord {
    pub latitude: f32,  // WGS84 coordinates
    pub longitude: f32, // WGS84 coordinates

    pub globe: String,          // WikiData entity ID describing the globe
    pub precision: Option<f32>, // saves 8 bytes compared to Option<f64>
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct WikiTime {
    pub time: String,  // example: "+2013-01-01T00:00:00Z"
    pub timezone: i16, // offset from UTC in minutes (can be negative)
    pub before: u16,
    pub after: u16, // before and after describe the uncertainty range of timestamp; the unit is given by the precision
    pub precision: u8, // 0 = billion years, 1 = 100 million years, ..., 7 = century, 8 = decade, 9 = year, 10 = month, 11 = day, 12 = hour, 13 = minute, 14 = second
    pub calendarmodel: CalendarModel, // given as URI; example: "http:\/\/www.wikidata.org\/entity\/Q1985727"
}

///convert a str to a DataValue::WikidataidQ or DataValue::WikidataidP
pub fn str_to_wikidataid(input: String) -> DataValue {
    let mut chars = input.chars();
    let first = chars
        .next()
        .expect("tried to convert empty string to wikidata id");
    let number = chars.as_str().parse::<u64>().unwrap_or(0);
    match first {
        'Q' => DataValue::WikidataidQ(number),
        'P' => DataValue::WikidataidP(number),
        'L' => DataValue::WikidataidL(number),
        _ => DataValue::Null(),
    }
}

/// get the str from SuperDatatype
fn d_get_str(input: SuperDatatype) -> String {
    match input {
        SuperDatatype::String(x) => x,
        _ => panic!("not a string"), //should not happen because this function is only called after datatype is checked
    }
}

fn get_entity_from_iri(iri: &str) -> u64 {
    lazy_static! {
        static ref RE: Regex = Regex::new(r"Q(\d+)$").unwrap();
    }

    RE.captures_iter(iri)
        .next()
        .unwrap()
        .get(1)
        .unwrap()
        .as_str()
        .parse()
        .unwrap()
}

fn super_datatype_to_datavalue(input: SuperDatatype) -> DataValue {
    match input {
        SuperDatatype::Entityid(x) => str_to_wikidataid(x.id),
        SuperDatatype::Globecoordinate(x) => match x.precision {
            Some(precision) => DataValue::Coord({
                Coord {
                    latitude: NotNan::new(x.latitude).unwrap(),
                    longitude: NotNan::new(x.longitude).unwrap(),
                    globe: get_entity_from_iri(&x.globe),
                    precision: Some(NotNan::new(precision).unwrap()),
                }
            }),
            None => DataValue::Coord({
                Coord {
                    latitude: NotNan::new(x.latitude).unwrap(),
                    longitude: NotNan::new(x.longitude).unwrap(),
                    globe: get_entity_from_iri(&x.globe),
                    precision: None,
                }
            }),
        },
        SuperDatatype::Quantity(x) => DataValue::Quantity(Box::new(x.clone())),
        SuperDatatype::Time(x) => DataValue::Time({
            let (year, month, day, hour, minute, second) = match_date::<serde_json::Error>(&x.time)
                .expect("Error while converting string to date");

            Time {
                year,
                month,
                day,
                hour,
                minute,
                second,
                before: x.before,
                after: x.after,
                precision: x.precision,
                timezone: x.timezone,
                calendarmodel: x.calendarmodel,
            }
        }),
        SuperDatatype::MonolinText(x) => DataValue::MonolinText(Box::new(x.clone())),
        _ => panic!("SuperDatatype was string"), //should not happen because this function is only called after datatype is checked
    }
}

///get Datavalue from Snak; is null if Snak is somevalue or novalue
pub fn get_datavalue(input: Snak) -> DataValue {
    match input.datavalue {
        Some(x) => match input.datatype {
            SnakDatatype::String => DataValue::String(d_get_str(x.value)),
            SnakDatatype::GeoShape => DataValue::GeoShape(d_get_str(x.value)),
            SnakDatatype::CommonsMedia => DataValue::Media(d_get_str(x.value)),
            SnakDatatype::Url => DataValue::Url(d_get_str(x.value)),
            SnakDatatype::Math => DataValue::MathExp(d_get_str(x.value)),
            SnakDatatype::MusicalNotation => DataValue::MusicNotation(d_get_str(x.value)),
            SnakDatatype::TabularData => DataValue::Tabular(d_get_str(x.value)),
            SnakDatatype::GlobeCoordinate => super_datatype_to_datavalue(x.value),
            SnakDatatype::WikibaseItem => super_datatype_to_datavalue(x.value),
            SnakDatatype::WikibaseProperty => super_datatype_to_datavalue(x.value),
            SnakDatatype::WikibaseLexeme => super_datatype_to_datavalue(x.value),
            SnakDatatype::WikibaseSense => super_datatype_to_datavalue(x.value),
            SnakDatatype::WikibaseForm => super_datatype_to_datavalue(x.value),
            SnakDatatype::Quantity => super_datatype_to_datavalue(x.value),
            SnakDatatype::Time => super_datatype_to_datavalue(x.value),
            SnakDatatype::Monolingualtext => super_datatype_to_datavalue(x.value),
            SnakDatatype::ExternalId => DataValue::Identifier(d_get_str(x.value)),
            SnakDatatype::EntitySchema => DataValue::Null(),
            SnakDatatype::Missing => DataValue::Null(),
        },
        None => DataValue::Null(),
    }
}

impl<'de> Deserialize<'de> for Time {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let time = <WikiTime>::deserialize(deserializer)?;
        let (year, month, day, hour, minute, second) = match_date(&time.time)?;
        Ok(Time {
            year,
            month,
            day,
            hour,
            minute,
            second,
            before: time.before,
            after: time.after,
            precision: time.precision,
            timezone: time.timezone,
            calendarmodel: time.calendarmodel,
        })
    }
}
