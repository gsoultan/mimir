// Copyright (c) 2026 Gembit Soultan Shirazi
// SPDX-License-Identifier: Apache-2.0
//
// This file is part of mimir, a pure-Go machine learning framework,
// created and owned by Gembit Soultan Shirazi.
// It is licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License in the LICENSE file at the root
// of this repository or at http://www.apache.org/licenses/LICENSE-2.0.
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

package forecast

import (
	"math"
	"time"
)

// Event is a day or days that move sales, such as a holiday or a sale,
// whose effect starts Before days ahead, as shoppers stock up before
// Lebaran, and lasts After days past.
type Event struct {
	Name  string
	Dates []time.Time
	// Before and After are the days before the nearest of Dates and
	// after it that the event's column counts.
	Before, After int
}

// Events returns, for the step at each of steps, one column per event:
// the days from the event's nearest date, negative before it, when
// within its Before and After days, and NaN otherwise. Give the columns
// to Inputs for the past steps and to ForecastWith for the steps to
// come, so the trees learn what the days around each event do:
//
//	days := forecast.Events(dates, forecast.Lebaran(), forecast.Harbolnas())
//
// A step stands for the day it starts on, so weekly steps count days
// from the week's first day.
func Events(steps []time.Time, events ...Event) [][]float32 {
	out := make([][]float32, len(steps))
	for i, s := range steps {
		row := make([]float32, len(events))
		day := civilDay(s)
		for j, e := range events {
			row[j] = float32(math.NaN())
			best := math.MaxInt
			for _, d := range e.Dates {
				off := day - civilDay(d) // days after d
				if off < -e.Before || off > e.After {
					continue
				}
				if abs(off) < abs(best) {
					best = off
				}
			}
			if best != math.MaxInt {
				row[j] = float32(best)
			}
		}
		out[i] = row
	}
	return out
}

func abs(v int) int {
	if v < 0 {
		return -v
	}
	return v
}

// civilDay returns the days from 1 January 1970 to t's calendar date, in
// t's own location, so a date at midnight in Jakarta stays that date.
func civilDay(t time.Time) int {
	y, m, d := t.Date()
	return int(time.Date(y, m, d, 0, 0, 0, 0, time.UTC).Unix() / 86400)
}

func day(y int, m time.Month, d int) time.Time { return time.Date(y, m, d, 0, 0, 0, 0, time.UTC) }

// Annual returns an event on the same month and day of each year from
// first to last, such as a national day or a dated sale.
func Annual(name string, month time.Month, dayOfMonth, first, last, before, after int) Event {
	e := Event{Name: name, Before: before, After: after}
	for y := first; y <= last; y++ {
		e.Dates = append(e.Dates, day(y, month, dayOfMonth))
	}
	return e
}

// Lebaran returns Idul Fitri, 1 Syawal, in Indonesia from 2015 to 2030,
// counting from two weeks before, when the shopping and travel start, to
// a week after. The dates to 2026 are the government's; later ones are
// the expected dates, which the sighting of the moon can move by a day.
// To use other dates, or other days around them, make an Event.
func Lebaran() Event {
	return Event{Name: "lebaran", Before: 14, After: 7, Dates: []time.Time{
		day(2015, time.July, 17), day(2016, time.July, 6), day(2017, time.June, 25),
		day(2018, time.June, 15), day(2019, time.June, 5), day(2020, time.May, 24),
		day(2021, time.May, 13), day(2022, time.May, 2), day(2023, time.April, 22),
		day(2024, time.April, 10), day(2025, time.March, 31), day(2026, time.March, 21),
		day(2027, time.March, 10), day(2028, time.February, 27), day(2029, time.February, 15),
		day(2030, time.February, 5),
	}}
}

// Harbolnas returns Indonesia's national online shopping day, 12
// December, from 2012 to 2040, counting from 3 days before to 1 after.
func Harbolnas() Event {
	return Annual("harbolnas", time.December, 12, 2012, 2040, 3, 1)
}
